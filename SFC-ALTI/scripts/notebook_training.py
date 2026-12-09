"""Notebook controls and views; experiment algorithms remain in sfc_alti."""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import asyncio
from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo
import html
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/envs/feature-circuits/bin/python")
TERMINAL = {"completed", "failed", "stopped", "interrupted"}
STAGE_NAMES = {"prepare": "模型与数据 / 原始 ALTI 检查", "train": "SAE 训练或加载",
    "quality": "SAE 质量检查", "discover": "候选特征发现", "select": "真实特征消融",
    "attribute": "Token 归因", "evaluate": "Comp/Suff 评价", "startup": "初始化与固定模型版本"}

def read_json(path, default=None):
    try:
        return _bert_paths().loads_result_json(Path(path).read_text())
    except (OSError, ValueError):
        return default

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)

def process_matches(pid, job_file):
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        proc = Path("/proc") / str(pid)
        if proc.joinpath("stat").read_text().split(") ", 1)[1].split()[0] == "Z":
            return False
        argv = proc.joinpath("cmdline").read_bytes().split(b"\0")
        return str(ROOT / "scripts/notebook_worker.py").encode() in argv and str(job_file).encode() in argv
    except OSError:
        return False

def tail(path, lines=18):
    try:
        with Path(path).open(errors="replace") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 24000))
            return "".join(deque(stream, maxlen=lines))
    except OSError:
        return ""

def training_figure(logs, layer, fixture=False):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.2), layout="constrained")
    axes = axes.ravel()
    x = [row["step"] + 1 for row in logs]
    specs = [("reconstruction_sum_dim_loss", "Logged batch reconstruction loss", "Mean token sum of squared error"),
             ("validation_mse", "Validation reconstruction MSE", "MSE per activation dimension"),
             ("l0", "Active features per token", "Mean L0"),
             ("alive_features", "Alive features on validation data", "Feature count")]
    for ax, (key, title, label) in zip(axes, specs):
        ax.plot(x, [row.get(key, float("nan")) for row in logs], color="#2463a6", marker=".", linewidth=1.7)
        ax.set(title=title, xlabel="Completed optimizer updates", ylabel=label)
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    fig.suptitle(("Synthetic software fixture | " if fixture else "BERT-SST2 | ") + f"SAE layer {layer}")
    return fig

def comparison_figure(summary):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.1), layout="constrained")
    names = list(summary["methods"])
    colors = {"original_alti": "#333333"}
    patterns = ["-", "--", "-.", ":", "--", "-."]
    for index, (method, data) in enumerate(summary["methods"].items()):
        color = colors.get(method, "#2463a6" if "gated" in method else "#b57a14" if "conditioned" in method else "#7f8790")
        for ax, kind in zip(axes, ["comp", "suff"]):
            x = [0] + summary["protocol"]["ratios"]
            y = [100 * v for v in data[kind + "_mean_curve"]]
            ax.plot(x, y, label=method, color=color, linestyle=patterns[index % len(patterns)],
                    marker=["o", "s", "^", "x", "D", "v"][index % 6], markersize=3, linewidth=1.5)
            intervals = data.get(kind + "_curve_ci")
            if intervals:
                ax.fill_between(x, [100*r["ci_low"] for r in intervals],
                                [100*r["ci_high"] for r in intervals], color=color, alpha=.07)
    for ax, kind in zip(axes, ["Comp (higher is better)", "Suff (lower is better)"]):
        ax.set(title=kind, xlabel="Fraction of content tokens", ylabel="Probability drop (percentage points)")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=8, loc="best")
    role = summary.get("evaluation_role", "unknown")
    fig.suptitle(("Synthetic fixture: software check only" if summary.get("fixture_only") else "BERT-SST2") +
                 f" | {role} | n={summary['sample_count']} | shaded: 95% sample bootstrap CI")
    return fig

class TrainingNotebook:
    def __init__(self, options):
        from sfc_alti.config import load_config
        from sfc_alti.io_utils import canonical_hash
        self.options = dict(options)
        self.resume=options.get("resume","auto")
        if self.resume not in ("auto","required","off"):raise ValueError("Invalid RESUME mode")
        from scripts.sae_resume import install
        install()
        self.preset = options.get("preset", "pilot")
        if self.preset not in ("pilot", "full"):
            raise ValueError("preset must be pilot/full")
        self.config = load_config(ROOT / f"configs/bert_sst2_{self.preset}_run.yaml",
                                  options.get("overrides", {}))
        if (self.config["dataset"] != "sst2" or self.config["model"] != "bert" or
            self.config["backend"] != "hf" or not str(self.config["device"]).startswith("cuda") or
            self.config["mode"] not in ("pilot", "full") or not self.config["require_sae_quality"]):
            raise ValueError("This training notebook requires real BERT-SST2, CUDA and the SAE quality gate.")
        self.source_key = canonical_hash(self.config)[:16]
        self.state_dir = ROOT / "logs/notebook_training" / self.source_key
        self.runner_state = ROOT / "logs/bert_sst2_runs" / self.source_key
        self._task = None
        self._widgets = None
        self._chart_signature = None
        self._location_cache = {}

    def environment(self):
        import importlib.metadata as md
        import torch
        return {"python": sys.executable, "expected_python": str(PYTHON),
                "kernel_matches": Path(sys.executable).absolute() == PYTHON,
                "torch": md.version("torch"), "transformers": md.version("transformers"),
                "cuda_available": torch.cuda.is_available(),
                "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "preset": self.preset, "layers": self.config["sae_layers"],
                "steps_per_layer": self.config["sae_steps"],
                "requested_final_samples": self.config["num_samples"],
                "allow_training": bool(self.options.get("allow_training", False)),
                "confirm_final": bool(self.options.get("confirm_final", False))}

    def latest_job(self):
        info = read_json(self.state_dir / "latest_job.json", {})
        return read_json(info.get("job_file", ""), {}) if info else {}

    def snapshot(self):
        job = self.latest_job()
        if not job:
            return {"status": "idle", "message": "尚未启动 Notebook 任务。可浏览已有结果。"}
        progress = read_json(Path(job["job_dir"]) / "progress.json", {})
        state = dict(job)
        state.update(progress)
        if state.get("status") not in TERMINAL and not process_matches(state.get("pid"), state["job_file"]):
            state.update(status="interrupted", message="任务进程已退出；请查看日志。新机制保存的完整断点会自动恢复；旧权重文件不能精确续训。")
        return state

    def run_dir(self):
        state = self.snapshot()
        location = state.get("run_dir")
        if not location:
            location = read_json(self.runner_state / "latest_run.json", {}).get("run_dir")
        if not location:
            return None
        run = Path(location).resolve()
        if not run.is_relative_to(ROOT / "results"):
            raise ValueError("Unexpected result directory")
        return run

    def start(self, stage):
        if stage not in ("prepare", "validate", "test"):
            raise ValueError("stage must be prepare/validate/test")
        if stage == "test" and not self.options.get("confirm_final"):
            raise RuntimeError("先固定验证集协议，再在主配置设 confirm_final=True 并重新执行配置与控制面板单元格。")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("当前没有 CUDA GPU；未下载模型、未启动训练。GPU 可用后重新运行环境与控制面板单元格。")
        run = self.run_dir()
        if stage != "prepare" and (run is None or not (run / "real_gpu_alti_preflight.json").exists()):
            raise RuntimeError("请先完成 prepare，确认真实 BERT 与原始 ALTI 正常。")
        if stage == "test" and not (run / "comp_suff_summary_validation.json").exists():
            raise RuntimeError("请先完成验证集的完整流程。")
        import fcntl
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "launch.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            old = self.snapshot()
            if old.get("status") not in TERMINAL | {"idle"}:
                raise RuntimeError(f"已有任务正在运行，PID={old.get('pid')}。")
            job_id = stage + "/session_" + str(len(list((self.state_dir / "jobs" / stage).glob("session_*")))+1).zfill(6)
            job_dir = self.state_dir / "jobs" / job_id
            job_dir.mkdir(parents=True)
            source_config = self.state_dir / "source_config.json"
            atomic_json(source_config, self.config)
            job_file = job_dir / "job.json"
            job = {"job_id": job_id, "job_dir": str(job_dir), "job_file": str(job_file),
                   "config_path": str(source_config), "source_key": self.source_key,
                   "resume": self.resume, "resume_runtime": True,
                   "action": stage, "allow_training": bool(self.options.get("allow_training", False)),
                   "confirm_final": bool(self.options.get("confirm_final", False)),
                   "status": "starting", "created_at": time.time(), "pid": None}
            atomic_json(job_file, job)
            env = os.environ.copy()
            env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
            with (job_dir / "console.log").open("ab", buffering=0) as log:
                child = subprocess.Popen([str(PYTHON), "-B", "-u", str(ROOT / "scripts/notebook_worker.py"),
                    "--job", str(job_file)], cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job["pid"] = child.pid
            atomic_json(job_file, job)
            atomic_json(self.state_dir / "latest_job.json", {"job_file": str(job_file)})
        self.refresh()
        return {"stage": stage, "pid": child.pid, "log": str(job_dir / "console.log"),
                "training_allowed": job["allow_training"]}

    def stop(self):
        state = self.snapshot()
        if process_matches(state.get("pid"), state.get("job_file")):
            os.killpg(state["pid"], signal.SIGTERM)
            return "已发送停止信号。已完成层可复用；新机制任务从最后成功提交的完整断点恢复；旧任务仅保留已完成层。"
        return "没有可停止的 Notebook 任务。"

    def training_logs(self):
        run = self.run_dir()
        if run is None:
            return {}
        manifest = read_json(run / "manifest.json", {})
        if not manifest:
            return {}
        cache_key = str(run)
        if cache_key not in self._location_cache:
            partitions = read_json(run / "data_partitions.json")
            if not partitions:
                return {}
            from scripts.sae_resume import checkpoint_location, LEGACY_LOCATION
            if not (run/"identity.json").exists():checkpoint_location=LEGACY_LOCATION
            self._location_cache[cache_key] = {
                layer: checkpoint_location(manifest["model"], layer, partitions.get("train", []),
                                           manifest["config"], partitions.get("validation", []))
                for layer in manifest["config"]["sae_layers"]}
        result = {}
        for layer, location in self._location_cache[cache_key].items():
            complete = read_json(location / "complete.json", {})
            if complete:
                log = _bert_paths().result_path(ROOT / complete["best_checkpoint"])
                path = log.parent / "training_log.json"
            else:
                attempts = ([location/"training_log.json"] if (location/"training_log.json").exists() else sorted(location.glob("attempt-*/training_log.json"), key=lambda p: p.stat().st_mtime))
                path = attempts[-1] if attempts else None
            if path:
                rows = read_json(path, [])
                if rows:
                    result[layer] = {"rows": rows, "path": str(path), "complete": bool(complete),
                                     "best_quality": complete.get("quality")}
        return result

    def paths(self):
        state = self.snapshot()
        return {"project": str(ROOT), "run_dir": str(self.run_dir()) if self.run_dir() else None,
                "console_log": str(Path(state["job_dir"]) / "console.log") if state.get("job_dir") else None,
                "progress": str(Path(state["job_dir"]) / "progress.json") if state.get("job_dir") else None,
                "pinned_config": str(self.runner_state / "pinned_config.json"),
                "source_config_hash": self.source_key}

    def show_status(self):
        from IPython.display import display
        import pandas as pd
        state = self.snapshot()
        display({k: state.get(k) for k in ("status", "action", "active_stage", "message", "pid", "run_dir")})
        rows = self._stage_rows()
        if rows:
            display(pd.DataFrame(rows))

    def _stage_rows(self):
        run = self.run_dir()
        manifest = read_json(run / "manifest.json", {}) if run else {}
        stages = manifest.get("stages", {})
        state = self.snapshot()
        current = state.get("active_stage", "").split(":", 1)[0]
        keys = [("sae", "train"), ("discovery", "discover"), ("causal_selection", "select"),
                ("attribution_validation", "attribute"), ("evaluation_validation", "evaluate"),
                ("attribution_test", "attribute"), ("evaluation_test", "evaluate")]
        rows = [{"stage": "真实 GPU / 原始 ALTI", "state": "complete" if run and (run/"real_gpu_alti_preflight.json").exists() else "pending"}]
        for artifact, call in keys:
            active = current == call and state.get("status") in ("running", "starting")
            if "_test" in artifact:
                active = active and state.get("action") == "test"
            elif "_validation" in artifact:
                active = active and state.get("action") == "validate"
            rows.append({"stage": artifact, "state": stages.get(artifact, {}).get("status", "running" if active else "pending")})
        quality = read_json(run / "sae_quality.json", []) if run else []
        gate = "passed" if quality and all(r["quality"]["quality_gate_passed"] for r in quality) else "failed" if quality else "pending"
        rows.insert(2, {"stage": "SAE 质量门槛", "state": gate})
        return rows

    def show_training(self, layer=None):
        from IPython.display import display
        import pandas as pd
        import matplotlib.pyplot as plt
        logs = self.training_logs()
        if not logs:
            print("尚无训练指标。启动训练后，在此查看曲线；实时面板会自动更新。")
            return
        rows = []
        for index, item in logs.items():
            row = item["rows"][-1]
            rows.append({"layer": index, "completed": item["complete"], "last_logged_update": row["step"]+1,
                         "validation_mse": row["validation_mse"], "L0": row["l0"],
                         "alive_features": row["alive_features"], "elapsed_seconds": row["elapsed_seconds"]})
        display(pd.DataFrame(rows))
        chosen = layer if layer is not None else max(logs, key=lambda i: Path(logs[i]["path"]).stat().st_mtime)
        if chosen not in logs:
            print(f"Layer {chosen} 尚无日志。")
            return
        manifest = read_json(self.run_dir() / "manifest.json", {})
        fig = training_figure(logs[chosen]["rows"], chosen, manifest.get("model", {}).get("fixture", False))
        display(fig)
        plt.close(fig)

    def show_quality(self):
        from IPython.display import display
        import pandas as pd
        run = self.run_dir()
        reports = read_json(run / "sae_quality.json", []) if run else []
        if not reports:
            reports = [{"layer": layer, "quality": item["best_quality"]} for layer, item in self.training_logs().items() if item["best_quality"]]
        if not reports:
            print("尚无完成层的 SAE 质量报告。")
            return
        rows = []
        for item in reports:
            q = item["quality"]
            rows.append({"layer": item["layer"], "MSE": q["reconstruction"]["mse"],
                "VE": q["reconstruction"]["variance_explained"], "CLS MSE": q["cls_reconstruction"]["mse"],
                "CLS VE": q["cls_reconstruction"]["variance_explained"], "L0": q["l0"],
                "alive": q["alive_features"], "features": q["total_features"],
                "CE change": q.get("ce_change"), "accuracy change": q.get("accuracy_change"),
                "prediction agreement": q["prediction_agreement"], "quality passed": q["quality_gate_passed"],
                "noop passed": item.get("noop", {}).get("passed")})
        display(pd.DataFrame(rows))
        print("验证门槛：VE >=", self.config["quality_min_ve"], "；预测一致率 >=", self.config["quality_min_agreement"],
              "；CE 增量 <=", self.config["quality_max_ce_increase"])

    def show_features(self, limit=20):
        from IPython.display import display
        import pandas as pd
        run = self.run_dir()
        selected = read_json(run / "causal_selection.json", {}) if run else {}
        if not selected:
            print("真实因果特征筛选尚未完成。")
            return
        display(pd.DataFrame([{"feature_set": name, "layer": int(layer), "features": len(ids)}
                 for name, layers in selected["feature_sets"].items() for layer, ids in layers.items()]))
        frame = pd.DataFrame(selected["feature_effects"])
        if not frame.empty:
            frame = frame.assign(abs_mean=frame["mean_effect"].abs()).sort_values("abs_mean", ascending=False)
            display(frame.head(limit))
        print(selected.get("redundancy_note", ""))

    def show_results(self, role="validation"):
        from IPython.display import display
        import matplotlib.pyplot as plt
        from sfc_alti.plotting import result_table
        run = self.run_dir()
        summary = read_json(run / f"comp_suff_summary_{role}.json", {}) if run else {}
        if not summary:
            print(f"{role} Comp/Suff 尚未完成。")
            return
        print("合成软件测试，不能用作 SST2 研究结论。" if summary.get("fixture_only") else "真实 BERT-SST2 评价")
        display(result_table(summary).round(6))
        fig = comparison_figure(summary)
        display(fig)
        plt.close(fig)
        display(summary.get("ranking_diagnostics", {}))
        display(summary["protocol"])

    def show_tokens(self, role="validation", sample_index=0):
        from IPython.display import display
        import pandas as pd
        run = self.run_dir()
        files = sorted((run / "attributions" / role).glob("*.json")) if run else []
        if not files:
            print(f"{role} 尚无 Token 归因。")
            return
        if not 0 <= sample_index < len(files):
            raise IndexError(f"sample_index must be between 0 and {len(files)-1}")
        record = read_json(files[sample_index])
        print("sample_id:", record["sample_id"], "target:", record["target_class"],
              "original probability:", record["original_probability"])
        frame = pd.DataFrame({"position": range(len(record["tokens"])), "token": record["tokens"]})
        for method, result in record["methods"].items():
            frame[method] = result["scores"]
        display(frame.head(200))
        display(pd.DataFrame([{"method": name, **{key: value.get(key) for key in
            ("runtime_seconds", "ranking_changed", "spearman_vs_original", "top_k_jaccard_vs_original", "top_k_tokens")}}
            for name, value in record["methods"].items()]))

    def dashboard(self):
        import ipywidgets as w
        from IPython.display import display
        self.close()
        buttons = [w.Button(description=label, layout=w.Layout(width=width)) for label, width in
                   [("1 准备模型 / ALTI", "170px"), ("2 训练并验证", "150px"),
                    ("3 最终测试", "140px"), ("刷新", "80px"), ("停止当前任务", "140px")]]
        self._widgets = {"header": w.HTML(), "stages": w.HTML(), "progress": w.FloatProgress(min=0, max=1, description="当前层:"),
                         "details": w.HTML(), "logs": w.HTML(), "message": w.HTML(),
                         "chart": w.Image(format="png", layout=w.Layout(width="100%")), "buttons": buttons}
        def action(name):
            try:
                result = self.stop() if name == "stop" else self.start(name)
                self._widgets["message"].value = "<pre>" + html.escape(str(result)) + "</pre>"
            except Exception as exc:
                self._widgets["message"].value = "<b style='color:#9c4515'>" + html.escape(str(exc)) + "</b>"
            self.refresh()
        for button, stage in zip(buttons[:3], ["prepare", "validate", "test"]):
            button.on_click(lambda _, stage=stage: action(stage))
        buttons[3].on_click(lambda _: self.refresh())
        buttons[4].on_click(lambda _: action("stop"))
        panel = w.VBox([w.HBox(buttons, layout=w.Layout(flex_flow="row wrap")), self._widgets["message"],
            self._widgets["header"], self._widgets["progress"], self._widgets["details"],
            self._widgets["stages"], self._widgets["chart"], self._widgets["logs"]])
        display(panel)
        self.refresh()
        async def watch():
            try:
                while True:
                    await asyncio.sleep(max(1, float(self.options.get("refresh_seconds", 3))))
                    self.refresh()
            except asyncio.CancelledError:
                pass
        try:
            self._task = asyncio.get_running_loop().create_task(watch())
        except RuntimeError:
            self._widgets["message"].value = "未发现 Notebook 事件循环，请使用刷新按钮。"
        return panel

    def refresh(self):
        if not self._widgets:
            return self.snapshot()
        state = self.snapshot()
        running = state.get("status") in ("starting", "running")
        now = time.time()
        age = now - state.get("updated_at", now)
        elapsed = now - state.get("created_at", now)
        stage = state.get("active_stage", "startup").split(":", 1)[0]
        gpu = self.environment()["cuda_available"]
        self._widgets["header"].value = "<b>" + html.escape(
            f"状态 {state['status']} | 当前阶段 {STAGE_NAMES.get(stage, stage)} | 耗时 {elapsed/60:.1f} 分钟 | 心跳 {age:.0f} 秒前") + "</b>"
        progress = state.get("training", {})
        done = progress.get("completed_updates", 0)
        total = progress.get("total_updates", self.config["sae_steps"])
        self._widgets["progress"].value = min(1, done / max(total, 1))
        self._widgets["details"].value = "<pre>" + html.escape(json.dumps(
            {"layer": progress.get("layer"), "completed_updates": done, "total_updates": total,
             "optimizer_updates_per_second": progress.get("updates_per_second"),
             "estimated_layer_seconds_remaining": progress.get("eta_seconds"),
             "completed_sae_layers": sorted(state.get("completed_layers", {}), key=int),
             "required_sae_layers": self.config["sae_layers"],
             "cuda_allocated_gib": progress.get("cuda_allocated_gib"),
             "work": state.get("work"), "message": state.get("message"),
             "run_dir": str(self.run_dir()) if self.run_dir() else None}, ensure_ascii=False, indent=2)) + "</pre>"
        rows = self._stage_rows()
        self._widgets["stages"].value = "<table><tr><th>阶段</th><th>状态</th></tr>" + "".join(
            "<tr><td style='padding:3px 18px 3px 0'>" + html.escape(r["stage"]) + "</td><td>" +
            html.escape(r["state"]) + "</td></tr>" for r in rows) + "</table>"
        for button in self._widgets["buttons"][:3]:
            button.disabled = running or not gpu
        self._widgets["buttons"][2].disabled = running or not gpu or not self.options.get("confirm_final", False)
        self._widgets["buttons"][4].disabled = not running
        log = Path(state["job_dir"]) / "console.log" if state.get("job_dir") else None
        text = tail(log, int(self.options.get("log_lines", 18))) if log else "尚未启动任务。"
        if not gpu:
            text = "当前无 CUDA GPU：可以浏览结果，启动按钮已禁用。\n" + text
        self._widgets["logs"].value = "<pre style='max-height:340px;overflow:auto;white-space:pre-wrap'>" + html.escape(text) + "</pre>"
        if run := self.run_dir():
            logs = self.training_logs()
            if logs:
                layer = progress.get("layer")
                if layer not in logs:
                    layer = max(logs, key=lambda i: Path(logs[i]["path"]).stat().st_mtime)
                path = Path(logs[layer]["path"])
                signature = (str(path), path.stat().st_mtime_ns)
                if signature != self._chart_signature:
                    import matplotlib.pyplot as plt
                    manifest = read_json(run / "manifest.json", {})
                    fig = training_figure(logs[layer]["rows"], layer, manifest.get("model", {}).get("fixture", False))
                    buffer = io.BytesIO()
                    fig.savefig(buffer, format="png", dpi=110)
                    plt.close(fig)
                    self._widgets["chart"].value = buffer.getvalue()
                    self._chart_signature = signature
        return state

    def close(self):
        if self._task:
            self._task.cancel()
            self._task = None
