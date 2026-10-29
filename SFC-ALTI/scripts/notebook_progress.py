"""Side-effect-only progress hooks, installed in a detached worker process."""
from functools import wraps
import os
from pathlib import Path
import threading
import time

from scripts.notebook_training import atomic_json

class ProgressWriter:
    def __init__(self, job):
        self.job = job
        self.path = Path(job["job_dir"]) / "progress.json"
        self.events = Path(job["job_dir"]) / "events.jsonl"
        self.lock = threading.RLock()
        self.finished = threading.Event()
        self.state = {**job, "pid": os.getpid(), "status": "running", "active_stage": "startup",
                      "updated_at": time.time(), "completed_stages": [], "completed_layers": {},
                      "message": "正在初始化；尚未开始优化器更新。"}
        self.emit("worker_started")
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()

    def emit(self, kind, **values):
        import json
        with self.lock:
            self.state.update(values)
            self.state["updated_at"] = time.time()
            atomic_json(self.path, self.state)
            if kind != "heartbeat":
                with self.events.open("a") as stream:
                    stream.write(json.dumps({"event": kind, "timestamp": self.state["updated_at"], **values},
                                            ensure_ascii=False, allow_nan=False) + "\n")

    def _heartbeat(self):
        while not self.finished.wait(3):
            self.emit("heartbeat")

    def finish(self, status, **values):
        self.finished.set()
        self.thread.join(timeout=4)
        self.emit("worker_finished", status=status, **values)

def install_progress_hooks(writer, config):
    """Wrap original calls; preserve arguments, return values, optimizer and loss."""
    import sfc_alti.pipeline as pipeline
    import sfc_alti.train_sae as training
    import sfc_alti.causal_feature_selection as selection
    import sfc_alti.compute_attributions as attribution
    import sfc_alti.evaluate_comp_suff as evaluation
    changes = []
    depth = [0]
    counter = {"done": 0, "total": None}

    def replace(obj, name, new):
        old = getattr(obj, name)
        changes.append((obj, name, old))
        setattr(obj, name, new)
        return old

    def stage_wrapper(name, original):
        @wraps(original)
        def wrapped(experiment, *args, **kwargs):
            top = depth[0] == 0
            depth[0] += 1
            role = args[0] if args and name in ("attribute", "evaluate") else kwargs.get("role", "test")
            tag = name + (":" + role if name in ("attribute", "evaluate") else "")
            if top:
                counter["done"] = 0
                partitions = experiment.partitions or {}
                count = None
                if name == "discover":
                    count = len(partitions.get("discovery", [])) * len(config["sae_layers"]) * 2
                elif name == "select":
                    count = len(partitions.get("causal_validation", [])) * len(config["sae_layers"])
                elif name in ("attribute", "evaluate"):
                    count = len(partitions.get(role, []))
                counter["total"] = count
                writer.emit("stage_started", active_stage=tag, work={"completed": 0, "total": count},
                            message="执行中；已存在的兼容产物会自动复用。")
                print("NOTEBOOK_STAGE_START=" + tag, flush=True)
            try:
                result = original(experiment, *args, **kwargs)
                if top:
                    done = list(writer.state["completed_stages"])
                    done.append(tag)
                    writer.emit("stage_completed", completed_stages=done,
                        run_dir=str(experiment.run_dir) if experiment.run_dir else None,
                        message="阶段完成：" + tag,
                        work={"completed": counter["total"] if counter["total"] is not None else counter["done"],
                              "total": counter["total"], "includes_cached_artifacts": True})
                    print("NOTEBOOK_STAGE_COMPLETE=" + tag, flush=True)
                return result
            except BaseException as exc:
                if top:
                    writer.emit("stage_failed", message=type(exc).__name__ + ": " + str(exc))
                raise
            finally:
                depth[0] -= 1
        return wrapped

    for name in ("prepare", "train", "quality", "discover", "select", "attribute", "evaluate"):
        original = getattr(pipeline.Experiment, name)
        replace(pipeline.Experiment, name, stage_wrapper(name, original))

    original_trainer = training.StandardTrainer
    @wraps(original_trainer)
    def trainer_factory(*args, **kwargs):
        trainer = original_trainer(*args, **kwargs)
        update = trainer.update
        layer = kwargs["layer"]
        steps = kwargs["steps"]
        started = time.perf_counter()
        last = [0.]
        first_step = [None]
        @wraps(update)
        def progress_update(step, batch):
            if first_step[0] is None:first_step[0]=step
            result = update(step, batch)
            now = time.perf_counter()
            if step == 0 or step == steps - 1 or now - last[0] >= 2:
                elapsed = now - started
                speed = (step + 1 - first_step[0]) / elapsed if elapsed > 0 else None
                import torch
                memory = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else None
                writer.emit("optimizer_progress", training={"layer": layer, "completed_updates": step + 1,
                    "total_updates": steps, "updates_per_second": speed,
                    "eta_seconds": (steps-step-1)/speed if speed else None,
                    "cuda_allocated_gib": memory},
                    message="优化器进度包含缓冲区刷新和间隔验证耗时；ETA 为当前层估计。")
                last[0] = now
            return result
        trainer.update = progress_update
        return trainer
    replace(training, "StandardTrainer", trainer_factory)

    original_train = training.train_or_load
    @wraps(original_train)
    def train_or_load(*args, **kwargs):
        result = original_train(*args, **kwargs)
        _, completion, reused = result
        done = dict(writer.state["completed_layers"])
        done[str(completion["layer"])] = {"reused": reused, "quality_passed": completion["quality"]["quality_gate_passed"],
                                         "best_checkpoint": completion["best_checkpoint"]}
        writer.emit("layer_completed", completed_layers=done)
        return result
    replace(training, "train_or_load", train_or_load)

    def counted(obj, name, stages):
        original = getattr(obj, name)
        @wraps(original)
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            stage = writer.state.get("active_stage", "").split(":", 1)[0]
            if stage in stages:
                counter["done"] += 1
                writer.emit("work_progress", work={"completed": counter["done"], "total": counter["total"]})
            return result
        replace(obj, name, wrapped)

    counted(selection, "feature_attribution", {"discover"})
    counted(selection, "ablate_nodes", {"select"})
    counted(attribution, "compute_sample", {"attribute"})
    counted(evaluation, "evaluate_sample", {"evaluate"})

    def uninstall():
        for obj, name, original in reversed(changes):
            setattr(obj, name, original)
    return uninstall
