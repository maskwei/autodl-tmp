"""Server-only numerical budget check, then launch the unchanged full workflow."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import os
import sys
import traceback


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--source-run',required=True)
    parser.add_argument('--original-index',required=True,type=int)
    parser.add_argument('--method',required=True)
    args=parser.parse_args()
    raw=json.loads(Path(args.config).read_text())
    root=Path(raw['experiment']['project']);sys.path[:0]=[str(root),str(root/'scripts')]
    import sae_complete_pipeline as pipeline
    cfg=pipeline.configure(raw);source=Path(args.source_run);output=Path(cfg['experiment']['output'])
    pipeline.update(cfg,state='running',stage='numerical_budget_recheck',pid=os.getpid(),
        recheck_original_index=args.original_index,recheck_method=args.method,
        previous_max_ig_nodes=6400,max_ig_nodes=cfg['experiment']['parameters']['ig_max_steps'])
    try:
        pipeline.common.configure(cfg['experiment']);torch=pipeline.common.libraries()
        from sfc_alti.model_loader import load_model
        from sfc_alti.train_sae import load_sae
        manifest=pipeline.read(source/'manifest.json')
        model,tokenizer,metadata=load_model(manifest['config'])
        analysis=source/'sfc'/cfg['experiment']['dataset']/'analysis'
        identity=pipeline.read(analysis/'identity.json');frozen=pipeline.read(analysis/'method_frozen.json')
        if metadata['model_fingerprint']!=identity['model']:raise ValueError('Diagnostic classifier differs')
        layers=identity['evaluation_layers']['evaluation_layers']
        source_root=Path(cfg['experiment']['source']);source_model=pipeline.read(source_root/'manifest.json')['model']
        saes={layer:load_sae(pipeline.read(source_root/'checkpoints'/f'layer_{layer:02d}_attention_output_ln/complete.json'),
                            source_model,manifest['config']['device']) for layer in layers}
        numerics=dict(frozen['config']['numerics'])
        numerics['max_steps']=cfg['experiment']['parameters']['ig_max_steps']
        ctx=SimpleNamespace(model=model,tokenizer=tokenizer,saes=saes,
            sets={'selected':identity['selected'],'activation_matched':identity['matched']},
            weights=pipeline.read(analysis/'frozen_causal_weights.json')['layers'],numerics=numerics,validation_layers=layers)
        engine,_=pipeline.make_engine(ctx)
        case=pipeline.read(analysis/'formal'/cfg['experiment']['dataset']/f'sample_{args.original_index:05d}/sfc_concept_ig.json')['input']
        print('NUMERICAL_RECHECK_START',case['sample_id'],args.method,numerics,flush=True)
        result=engine.attribute(case['input_ids'],case['target_class'],args.method)
        pipeline.common.write_json(output/'numerical_budget_recheck.json',dict(passed=True,sample_id=case['sample_id'],
            method=args.method,unchanged_algorithm=True,numerics=numerics,result=result,
            not_used_for_layer_or_weight_selection=True))
        print('NUMERICAL_RECHECK_PASS',result['ig_steps'],result['completeness_abs_error'],result['completeness_tolerance'],flush=True)
        # The new worker waits for this process to exit and release its CUDA
        # context. No simultaneous GPU experiment is launched here.
        job=pipeline.start(cfg)
        print('PIPELINE_LAUNCH',json.dumps({k:job.get(k) for k in ['action','state','pid','stage']}),flush=True)
    except BaseException as exc:
        pipeline.update(cfg,state='blocked_numerical_gate',error_type=type(exc).__name__,error=str(exc),
                        traceback=traceback.format_exc())
        pipeline.common.write_json(output/'numerical_budget_recheck.json',dict(passed=False,error=str(exc),unchanged_algorithm=True))
        traceback.print_exc()
        raise


if __name__=='__main__':main()
