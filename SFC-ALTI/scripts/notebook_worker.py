#!/usr/bin/env python3
"""Detached bridge to the existing formal BERT-SST2 runner."""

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
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job_file = args.job.resolve()
    if not job_file.is_relative_to(ROOT / "logs/notebook_training"):
        raise ValueError("Job file must be under independent notebook logs")
    job = _bert_paths().loads_result_json(job_file.read_text())
    if job["action"] not in ("prepare", "validate", "test"):
        raise ValueError("Invalid stage")
    from scripts.notebook_progress import ProgressWriter, install_progress_hooks
    writer = ProgressWriter(job)
    restore = None
    def stop(signum, frame):
        raise KeyboardInterrupt("Notebook requested stop")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        from sfc_alti.config import load_config, setup_environment
        setup_environment()
        config = load_config(job["config_path"])
        from scripts.sae_resume import install
        install()
        restore = install_progress_hooks(writer, config)
        argv = [str(ROOT / "scripts/bert_sst2_runner.py"), "--config", job["config_path"],
                "--stage", job["action"], "--resume", job.get("resume", "auto")]
        if job.get("allow_training"):
            argv.append("--allow-training")
        if job.get("confirm_final"):
            argv.append("--confirm-final")
        sys.argv = argv
        runpy.run_path(argv[0], run_name="__main__")
        writer.finish("completed", exit_code=0, message="任务完成。可在下方结果单元格读取真实产物。")
        return 0
    except KeyboardInterrupt as exc:
        writer.finish("stopped", exit_code=130, message=str(exc))
        print("NOTEBOOK_TASK_STOPPED", flush=True)
        return 130
    except BaseException as exc:
        traceback.print_exc()
        code = exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
        writer.finish("failed", exit_code=code, message=type(exc).__name__ + ": " + str(exc))
        return code
    finally:
        if restore:
            restore()

if __name__ == "__main__":
    raise SystemExit(main())
