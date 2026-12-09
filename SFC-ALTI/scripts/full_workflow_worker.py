#!/usr/bin/env python3
"""One detached preparation/SAE/selection stage for the full Notebook."""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import argparse,json,os,runpy,signal,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--job",type=Path,required=True);args=parser.parse_args()
    path=args.job.resolve()
    if not path.is_relative_to(ROOT/"logs/full_workflow"):raise ValueError("Unexpected workflow job path")
    job=_bert_paths().loads_result_json(path.read_text())
    stage=job["action"]
    if stage not in ("prepare","train","quality","discover","select"):raise ValueError("Unknown workflow stage")
    os.environ["SFC_ALTI_RESUME"]=job.get("resume","auto")
    from sfc_alti.config import setup_environment,load_config
    setup_environment()
    import yaml
    from sfc_alti.io_utils import canonical_hash,read_json,write_json,file_lock
    config=load_config(yaml.safe_load(Path(job["config_path"]).read_text()))
    from scripts.sae_resume import install
    install()
    from scripts.notebook_progress import ProgressWriter,install_progress_hooks
    writer=ProgressWriter(job);restore=None;original_resume_trainer=None
    def stop(signum,frame):raise KeyboardInterrupt("Workflow requested stop")
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        restore=install_progress_hooks(writer,config)
        # Resume code holds its own trainer reference. Route it through the same
        # side-effect-only progress wrapper; constructor and update math stay unchanged.
        from scripts import sae_resume as resume_runtime
        import sfc_alti.train_sae as training_runtime
        original_resume_trainer=resume_runtime.StandardTrainer
        resume_runtime.StandardTrainer=training_runtime.StandardTrainer
        if stage=="prepare":
            entry=ROOT/"scripts/bert_sst2_runner.py"
            sys.argv=[str(entry),"--config",job["config_path"],"--stage","prepare",
                      "--resume",job.get("resume","auto")]
            runpy.run_path(str(entry),run_name="__main__")
        else:
            state=ROOT/"logs/bert_sst2_runs"/canonical_hash(config)[:16]
            pinned=read_json(state/"pinned_config.json")
            if pinned["source_config_hash"]!=canonical_hash(config):raise ValueError("Pinned config differs")
            from sfc_alti.pipeline import Experiment
            experiment=Experiment(pinned["effective_config"])
            experiment.prepare()
            if stage=="train":
                experiment.train(bool(job.get("allow_training",False)))
            elif stage=="quality":
                experiment.train(False);experiment.quality()
            elif stage=="discover":
                experiment.train(False);experiment.quality()
                result=experiment.discover(True)
                write_json(experiment.run_dir/"discovery_overview.json",{
                    "samples":len(result["discovery_sample_ids"]),
                    "layers":{k:{"dictionary_size":v["dictionary_size"],"candidate_features":len(v["universe"]),
                        "scope":v["scope"],"tokens":v["tokens"]} for k,v in result["layers"].items()}})
            else:
                experiment.train(False);experiment.quality()
                result=experiment.select(True)
                write_json(experiment.run_dir/"selection_overview.json",{
                    "validation_samples":len(result["validation_sample_ids"]),
                    "feature_counts":{name:{k:len(v) for k,v in layers.items()} for name,layers in result["feature_sets"].items()},
                    "causal_node_effects":len(result["node_effects"]),"feature_effect_rows":len(result["feature_effects"])})
            writer.emit("workflow_stage_done",run_dir=str(experiment.run_dir))
        writer.finish("completed",exit_code=0,message="阶段完成："+stage)
        return 0
    except KeyboardInterrupt as exc:
        writer.finish("stopped",exit_code=130,message=str(exc));return 130
    except BaseException as exc:
        traceback.print_exc()
        writer.finish("failed",exit_code=1,message=type(exc).__name__+": "+str(exc));return 1
    finally:
        if original_resume_trainer is not None:
            resume_runtime.StandardTrainer=original_resume_trainer
        if restore:restore()

if __name__=="__main__":raise SystemExit(main())
