#!/usr/bin/env python3
"""Execute the training notebook in preview mode; never starts a training worker."""
import json
import os
from pathlib import Path
import queue
import sys
import time
import uuid

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    from jupyter_client import KernelManager
    path = ROOT / "notebooks/02_BERT_SST2_Training.ipynb"
    nb = json.loads(path.read_text())
    runtime = ROOT / "cache/jupyter"
    runtime.mkdir(parents=True, exist_ok=True)
    out = ROOT / "logs/notebook_training_validation"
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
               JUPYTER_RUNTIME_DIR=str(runtime), MPLCONFIGDIR=str(ROOT/"cache/matplotlib"))
    manager = KernelManager(kernel_name="feature-circuits-uv",
                            connection_file=str(runtime/(uuid.uuid4().hex+".json")))
    client = None
    cells = []
    try:
        manager.start_kernel(cwd=str(ROOT), env=env, extra_arguments=["--HistoryManager.hist_file=:memory:"])
        client = manager.blocking_client()
        client.start_channels()
        client.wait_for_ready(timeout=45)
        def execute(source, cell=None):
            msg_id = client.execute(source, store_history=False, allow_stdin=False, stop_on_error=True)
            deadline = time.monotonic() + 120
            if cell is not None:
                cell["outputs"] = []
            while time.monotonic() < deadline:
                try:
                    msg = client.get_iopub_msg(timeout=10)
                except queue.Empty:
                    continue
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                typ, value = msg["msg_type"], msg["content"]
                if typ == "error":
                    raise RuntimeError("\n".join(value["traceback"]))
                if cell is not None:
                    if typ == "execute_input":
                        cell["execution_count"] = value["execution_count"]
                    elif typ == "stream":
                        cell["outputs"].append({"output_type":"stream", "name":value["name"], "text":value["text"]})
                    elif typ in ("display_data", "execute_result"):
                        output = {"output_type":typ, "data":value["data"], "metadata":value.get("metadata",{})}
                        if typ == "execute_result":
                            output["execution_count"] = value["execution_count"]
                        cell["outputs"].append(output)
                if typ == "status" and value["execution_state"] == "idle":
                    break
            else:
                raise TimeoutError("Notebook cell timed out")
            while True:
                reply = client.get_shell_msg(timeout=15)
                if reply.get("parent_header",{}).get("msg_id") == msg_id:
                    break
            if reply["content"]["status"] != "ok":
                raise RuntimeError(reply["content"])
        for index, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            execute("".join(cell["source"]), cell)
            cells.append(index)
            print(f"Training Notebook cell {index}: passed", flush=True)
        state_path = out / "widget_state.json"
        execute("import json, ipywidgets\nfrom pathlib import Path\n"
                + "Path(" + repr(str(state_path)) + ").write_text(json.dumps(ipywidgets.Widget.get_manager_state(drop_defaults=True)))\n"
                + "assert session.snapshot()['status'] == 'idle'\nsession.close()")
        nb["metadata"]["widgets"] = {"application/vnd.jupyter.widget-state+json": json.loads(state_path.read_text())}
        nb["metadata"]["sfc_alti"]["last_validation"] = "CPU preview: no training or real BERT evaluation executed"
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n")
        report = {"passed":True,"notebook":str(path),"kernel":"feature-circuits-uv",
                  "code_cells_executed":len(cells),"cell_indexes":cells,
                  "training_started":False,"real_sst2_evaluation":False,"original_jupyter_restarted":False}
        (out/"execution_report.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report,indent=2))
    finally:
        if client:
            client.stop_channels()
        manager.shutdown_kernel(now=True)
if __name__ == "__main__":
    main()
