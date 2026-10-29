import argparse
import json
import sys
from .config import load_config,setup_environment

def main(default_stage=None):
    parser=argparse.ArgumentParser(description='Independent BERT SAE + SFC-guided ALTI experiments')
    parser.add_argument('stage',nargs='?',default=default_stage or 'status',choices=['status','prepare','train','discover','select','attribute','evaluate','run','smoke'])
    parser.add_argument('--config')
    parser.add_argument('--set',action='append',default=[],metavar='KEY=JSON')
    parser.add_argument('--dataset',choices=['sst2','imdb','yelp'])
    parser.add_argument('--checkpoint')
    parser.add_argument('--mode',choices=['smoke','pilot','full'])
    parser.add_argument('--device')
    parser.add_argument('--role',choices=['validation','test'],default='test')
    parser.add_argument('--resume',choices=['auto','required','off'],default='auto')
    args=parser.parse_args()
    import os
    os.environ['SFC_ALTI_RESUME']=args.resume
    import yaml
    overrides={}
    for item in args.set:
        key,separator,value=item.partition('=')
        if not separator:parser.error('--set requires KEY=JSON/YAML scalar')
        overrides[key]=yaml.safe_load(value)
    for key in ['dataset','checkpoint','mode','device']:
        value=getattr(args,key)
        if value is not None:overrides[key]=value
    source=yaml.safe_load(open(args.config).read()) if args.config else {}
    source.update(overrides)
    if args.stage=='smoke':
        source.update(mode='smoke',backend='fixture',checkpoint=None,run_training=True,
                      run_feature_selection=True,run_attribution=True,run_evaluation=True)
    if args.stage=='train':source['run_training']=True
    if args.stage in ('discover','select'):source['run_feature_selection']=True
    setup_environment()
    from .pipeline import Experiment
    experiment=Experiment(source)
    if args.stage=='status':result=experiment.environment()
    elif args.stage=='prepare':result=experiment.prepare()
    elif args.stage=='train':result=experiment.train(True)
    elif args.stage=='discover':result=experiment.discover(True)
    elif args.stage=='select':result=experiment.select(True)
    elif args.stage=='attribute':result={'samples':len(experiment.attribute(args.role)),'run_dir':str(experiment.run_dir)}
    elif args.stage=='evaluate':result=experiment.evaluate(args.role)
    else:result=experiment.run()
    if args.stage in ('run','smoke') and 'summary' in result:
        from .plotting import result_table
        print(result_table(result['summary']).to_string(index=False))
        print(json.dumps({k:v for k,v in result.items() if k!='summary'},indent=2,default=str))
    elif args.stage in ('discover','select'):
        print(json.dumps({'run_dir':str(experiment.run_dir),'keys':list(result)},indent=2))
    else:print(json.dumps(result,indent=2,default=str))

if __name__=='__main__':main()
