#!/usr/bin/env python3
"""Wait for the existing mixed SAE trainer, execute 07, and retain its final outputs.

Run with /root/miniconda3/bin/python; notebook computation uses feature-circuits-uv.
This supervisor never imports the training module or starts incomplete SAE training.
"""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

NAME = "bert_sst2_mixed_sst2_imdb_yelp_wikitext2"
NB_NAME = "07_BERT_Mixed_SAE_SFC_Concept_IG"
KERNEL = "feature-circuits-uv"
EXPERIMENT_PYTHON = "/root/autodl-tmp/envs/feature-circuits/bin/python"
JUPYTER_PYTHON = "/root/miniconda3/bin/python"
TERMINAL = {"complete", "completed_with_failed_gates", "failed"}


def read_json(path, default=None):
    try:
        return _bert_paths().loads_result_json(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_identity(pid):
    """PID + boot ID + start ticks distinguish a live worker from a reused PID."""
    try:
        folder = Path("/proc") / str(int(pid))
        stat = (folder / "stat").read_text().rsplit(") ", 1)[1].split()
        args = (folder / "cmdline").read_bytes().split(b"\0")
        if stat[0] == "Z" or not args[0]:
            return None
        return {"pid": int(pid), "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "start_ticks": stat[19], "args": [s.decode(errors="replace") for s in args if s]}
    except (OSError, ValueError, IndexError):
        return None


def process_matches(identity):
    return bool(identity) and process_identity(identity["pid"]) == identity


def worker_identity(root, status):
    identity = process_identity(status.get("pid", -1))
    if identity and str(root / "scripts/mixed_sae_workflow.py") in identity["args"] and "--worker" in identity["args"]:
        return identity
    return None


def lock_is_held(path):
    import fcntl
    with Path(path).open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def renderers_running(root):
    target = str(root / "scripts/execute_mixed_sae_notebook.py")
    for folder in Path("/proc").iterdir():
        if folder.name.isdigit():
            identity = process_identity(folder.name)
            if identity and target in identity["args"]:
                return True
    return False


def execute_notebook(root, target, report_only):
    """Execute the unchanged server notebook in its pinned kernel, saving each cell."""
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager
    if KernelSpecManager().get_kernel_spec(KERNEL).argv[0] != EXPERIMENT_PYTHON:
        raise RuntimeError("Experiment kernelspec points to a different Python")
    source = root / "notebooks/bert_sst2_mixdata" / (NB_NAME + ".ipynb")
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    # Clear historical execution outputs in this new copy; source notebook is untouched.
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    def save(**kwargs):
        temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
        nbformat.write(notebook, temporary)
        temporary.replace(target)
        if "cell_index" in kwargs:
            print(f"NOTEBOOK_CELL {target.name} {kwargs['cell_index']}", flush=True)

    env = dict(os.environ, SFC_MIXED_REPORT_ONLY="1" if report_only else "0")
    save()
    try:
        NotebookClient(notebook, timeout=600, startup_timeout=120, kernel_name=KERNEL,
                       resources={"metadata": {"path": str(root)}},
                       on_cell_executed=save).execute(env=env)
        nbformat.validate(notebook)
        if any(o.output_type == "error" for c in notebook.cells if c.cell_type == "code" for o in c.outputs):
            raise RuntimeError("Executed notebook contains a cell error")
    finally:
        save()


def training_progress(out):
    rows = []
    for layer in range(12):
        folder = out / "checkpoints" / f"layer_{layer:02d}_attention_output_ln"
        complete = read_json(folder / "complete.json")
        resume = read_json(folder / "resume_status.json", {})
        rows.append({"layer": layer, "complete": complete is not None,
                     "saved_steps": resume.get("completed_steps", 0)})
    return rows


def verify_training(root, out):
    summary = read_json(out / "training_summary.json", {})
    if summary.get("complete") is not True or summary.get("layers") != 12 or summary.get("per_layer_steps") != 100000:
        raise RuntimeError("Missing successful 12-layer / 100000-step training_summary.json")
    expected_model = read_json(out / "manifest.json")["model"]["model_fingerprint"]
    records = []
    for layer in range(12):
        folder = out / "checkpoints" / f"layer_{layer:02d}_attention_output_ln"
        complete = read_json(folder / "complete.json", {})
        resume = read_json(folder / "resume_status.json", {})
        if (complete.get("layer") != layer or complete.get("model_fingerprint") != expected_model
                or complete.get("fixture") is not False
                or complete.get("trainer_config", {}).get("steps") != 100000
                or resume.get("completed_steps") != 100000):
            raise RuntimeError(f"Layer {layer} is incomplete or belongs to a different model")
        checkpoint = (_bert_paths().result_path(root / complete["best_checkpoint"])).resolve()
        if not checkpoint.is_relative_to(root.resolve()) or not checkpoint.is_file():
            raise RuntimeError(f"Layer {layer} checkpoint missing or outside project")
        digest = sha256(checkpoint)
        if digest != complete["checkpoint_sha256"] or digest != summary["sae_checkpoints"][str(layer)]:
            raise RuntimeError(f"Layer {layer} checkpoint checksum mismatch")
        records.append({"layer": layer, "checkpoint": str(checkpoint), "sha256": digest})
    return records


def verify_results(out):
    """A successful Python exit alone is insufficient: require the requested metrics."""
    analysis = read_json(out / "analysis_summary.json", {})
    path = out / "all_comp_suff_comparisons.csv"
    rows = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    expected = {("sst2", "sst2"), ("historical_clean_sst2", "sst2"),
                ("shared_A_to_sst2", "sst2"), ("shared_A_to_imdb", "imdb"),
                ("shared_A_to_yelp", "yelp"), ("domain_B_imdb", "imdb"), ("domain_B_yelp", "yelp")}
    observed = {(r["scope"], r["domain"]) for r in rows if r["method"] == "sfc_concept_ig"}
    for row in rows:
        if int(row["N"]) <= 0 or not all(math.isfinite(float(row[key])) for key in ("comp", "suff")):
            raise RuntimeError("Non-finite comp/suff or empty evaluation in final CSV")
    missing = sorted(expected - observed)
    return {"complete": analysis.get("complete") is True and not analysis.get("errors") and not missing,
            "rows": len(rows), "missing_scope_domains": missing, "analysis_errors": analysis.get("errors", []),
            "comp_suff_csv": str(path), "report": str(out / "MIXED_SAE_SFC_CONCEPT_IG_REPORT.md")}


class Supervisor:
    def __init__(self, root, run_dir, poll):
        self.root, self.run_dir, self.poll = root, run_dir, poll
        self.out = root / "results" / ('bert' if str(NAME).startswith('bert_') else '.') / NAME
        self.manifest = read_json(run_dir / "manifest.json")
        self.status = read_json(run_dir / "status.json", {})

    def update(self, state, **values):
        previous = self.status.get("state")
        self.status.update(state=state, pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(), **values)
        write_json(self.run_dir / "status.json", self.status)
        if state != previous:
            print(f"{self.status['updated_utc']} STATE {state}", flush=True)

    def source_check(self):
        for relative, digest in self.manifest["source_sha256"].items():
            if sha256(self.root / relative) != digest:
                raise RuntimeError(f"Source/input changed after installation: {relative}")

    def wait_training(self):
        while True:
            status = read_json(self.out / "status.json", {})
            worker = worker_identity(self.root, status)
            progress = training_progress(self.out)
            if worker or process_matches(self.manifest["training_process"]) or lock_is_held(self.out / "worker.lock"):
                # An independently launched full workflow can be adopted, never duplicated.
                if worker and "all" in worker["args"] and all(r["complete"] for r in progress):
                    self.update("adopting_existing_full_workflow", workflow_pid=worker["pid"])
                    return
                self.update("waiting_for_training", completed_layers=sum(r["complete"] for r in progress),
                            layers=progress, workflow_pid=status.get("pid"), workflow_stage=status.get("stage"))
                time.sleep(self.poll)
                continue
            if status.get("state") == "failed":
                raise RuntimeError("Training worker failed: " + str(status.get("error")))
            if not all(r["complete"] for r in progress):
                raise RuntimeError("Training worker stopped before all 12 SAE layers completed; no retraining started")
            self.source_check()
            self.update("verifying_completed_checkpoints", completed_layers=12)
            write_json(self.run_dir / "verified_training.json", verify_training(self.root, self.out))
            while renderers_running(self.root):
                self.update("waiting_for_training_notebook_renderer")
                time.sleep(self.poll)
            # Keep any other GPU computation ahead of this dependent job.
            busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
            if busy:
                self.update("waiting_for_gpu", gpu_processes=busy)
                time.sleep(self.poll)
                continue
            if status.get("state") in ("complete", "completed_with_failed_gates"):
                return
            self.update("launching_07_notebook")
            execute_notebook(self.root, self.run_dir / (NB_NAME + ".launch.ipynb"), report_only=False)
            status = read_json(self.out / "status.json", {})
            if status.get("requested_stage") != "all":
                raise RuntimeError("07 attached to a train-only job instead of launching the full workflow")
            if not worker_identity(self.root, status) and status.get("state") not in TERMINAL:
                raise RuntimeError("07 returned without an active or completed full workflow")
            return

    def run(self):
        import fcntl
        with (self.out / "post_training_supervisor.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another post-training supervisor already holds the experiment lock")
            try:
                self.wait_training()
                while True:
                    status = read_json(self.out / "status.json", {})
                    if worker_identity(self.root, status) or lock_is_held(self.out / "worker.lock"):
                        self.update("running_downstream", workflow_pid=status.get("pid"),
                                    workflow_stage=status.get("stage"), analysis_scope=status.get("analysis_scope"))
                        time.sleep(self.poll)
                        continue
                    if status.get("state") not in TERMINAL:
                        raise RuntimeError("Downstream worker stopped without a final status: " + str(status))
                    break
                while renderers_running(self.root):
                    self.update("waiting_for_final_notebook_renderer")
                    time.sleep(self.poll)
                self.update("saving_final_07_notebook", workflow_state=status.get("state"))
                target = self.run_dir / (NB_NAME + ".executed.ipynb")
                execute_notebook(self.root, target, report_only=True)
                published = self.root / "notebooks/bert_sst2_mixdata" / target.name
                temporary = published.with_name(published.name + f".{os.getpid()}.tmp")
                shutil.copyfile(target, temporary)
                temporary.replace(published)
                results = verify_results(self.out)
                write_json(self.run_dir / "result_verification.json", results)
                state = "complete" if status.get("state") == "complete" and results["complete"] else "completed_with_failed_gates"
                if status.get("state") == "failed":
                    state = "failed"
                self.update(state, executed_notebook=str(published), retained_notebook=str(target),
                            result_verification=results, workflow_error=status.get("error") if state == "failed" else None)
            except BaseException:
                self.update("failed", error=traceback.format_exc())
                traceback.print_exc()
                raise


def install(root, training_pid, poll):
    import fcntl
    out = root / "results" / ('bert' if str(NAME).startswith('bert_') else '.') / NAME
    with (out / "post_training_launch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = read_json(out / "post_training_job.json", {})
        if process_matches(previous.get("supervisor_process")):
            print(json.dumps(dict(action="attached", **previous), indent=2))
            return
        if lock_is_held(out / "post_training_supervisor.lock"):
            raise RuntimeError("An existing supervisor is active; inspect it before replacing the job pointer")
        status = read_json(out / "status.json", {})
        identity = worker_identity(root, status)
        if not identity or identity["pid"] != training_pid or "train" not in identity["args"]:
            raise RuntimeError("Requested training PID is not the current train-only mixed SAE worker")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = out / "post_training" / (stamp + "_" + str(os.getpid()))
        run_dir.mkdir(parents=True, exist_ok=False)
        sources = ["scripts/mixed_sae_workflow.py", "scripts/execute_mixed_sae_notebook.py",
                   "notebooks/bert_sst2_mixdata/" + NB_NAME + ".ipynb", "results/bert/" + NAME + "/identity.json"]
        manifest = {"training_process": identity, "project_root": str(root), "poll_seconds": poll,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "source_sha256": {relative: sha256(root / relative) for relative in sources},
                    "supervisor_sha256": sha256(Path(__file__)),
                    "experiment_python": EXPERIMENT_PYTHON, "jupyter_python": JUPYTER_PYTHON,
                    "kernel": KERNEL, "run_dir": str(run_dir)}
        write_json(run_dir / "manifest.json", manifest)
        # A real top-to-bottom read-only execution checks notebook, imports, and kernel now.
        # It saves a separate preflight copy and cannot call ensure_job().
        execute_notebook(root, run_dir / (NB_NAME + ".preflight.ipynb"), report_only=True)
        with (run_dir / "supervisor.log").open("a", buffering=1) as stream:
            process = subprocess.Popen([JUPYTER_PYTHON, "-u", str(Path(__file__).resolve()), "--watch",
                                        "--project-root", str(root), "--run-dir", str(run_dir), "--poll", str(poll)],
                                       cwd=root, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        supervisor_process = process_identity(process.pid)
        if supervisor_process is None:
            raise RuntimeError("Supervisor exited immediately; inspect " + str(run_dir / "supervisor.log"))
        receipt = dict(run_dir=str(run_dir), pid=process.pid, supervisor_process=supervisor_process,
                       status=str(run_dir / "status.json"), log=str(run_dir / "supervisor.log"))
        write_json(out / "post_training_job.json", receipt)
        print(json.dumps(dict(action="installed", **receipt), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--install", action="store_true")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--status", action="store_true")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--training-pid", type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--poll", type=int, default=30)
    args = parser.parse_args()
    root = args.project_root.resolve()
    if args.poll < 5:
        parser.error("poll interval must be at least 5 seconds")
    if args.install:
        if args.training_pid is None:
            parser.error("--install requires --training-pid")
        install(root, args.training_pid, args.poll)
    elif args.watch:
        if args.run_dir is None:
            parser.error("--watch requires --run-dir")
        Supervisor(root, args.run_dir.resolve(), args.poll).run()
    else:
        pointer = read_json(root / "results" / ('bert' if str(NAME).startswith('bert_') else '.') / NAME / "post_training_job.json", {})
        status = read_json(Path(pointer["status"]), {}) if pointer else {}
        print(json.dumps(dict(job=pointer, supervisor_alive=process_matches(pointer.get("supervisor_process")),
                              status=status), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
