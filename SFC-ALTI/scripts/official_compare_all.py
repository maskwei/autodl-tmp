#!/usr/bin/env python3
"""Run all six methods with official math and lossless bounded-memory storage."""
import argparse,gzip,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import official_comp_suff as official

_ORIGINAL_WRITE=official.write_json

def storage_identity(output):
    expected={"layout":"compact attribution JSON plus lossless node-effect gzip JSON",
              "storage_driver_sha256":official.file_hash(Path(__file__)),
              "official_entry_sha256":official.file_hash(Path(official.__file__))}
    path=Path(output)/"storage_identity.json"
    if path.exists():
        if official.read_json(path)!=expected:
            raise ValueError("Storage adapter identity differs; refusing to mix artifacts")
    else:_ORIGINAL_WRITE(path,expected)

def compact_write(path,value):
    path=Path(path)
    if path.parent.name=="attributions" and isinstance(value,dict) and "node_effects" in value:
        nodes=value["node_effects"]
        archive=path.with_suffix(".node_effects.json.gz")
        temp=archive.with_name(archive.name+".tmp-"+str(os.getpid()))
        archive.parent.mkdir(parents=True,exist_ok=True)
        try:
            with gzip.open(temp,"wt",encoding="utf-8",compresslevel=6) as stream:
                json.dump(nodes,stream,separators=(",",":"),allow_nan=False)
            with temp.open("rb") as stream:os.fsync(stream.fileno())
            os.replace(temp,archive)
        finally:
            if temp.exists():temp.unlink()
        compact={key:item for key,item in value.items() if key!="node_effects"}
        compact["node_effects_storage"]={"format":"gzip-json","path":str(archive.relative_to(ROOT)),
            "count":len(nodes),"all_numeric_values_preserved":True}
        _ORIGINAL_WRITE(path,compact)
        # The upstream entry accumulates records for scoring: keep only the compact
        # record in RAM; the complete causal evidence remains on disk.
        value.clear();value.update(compact)
        return
    _ORIGINAL_WRITE(path,value)

def load_node_effects(record):
    if "node_effects" in record:return record["node_effects"]
    storage=record["node_effects_storage"]
    path=ROOT/storage["path"]
    if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError("Node archive outside project")
    with gzip.open(path,"rt",encoding="utf-8") as stream:values=json.load(stream)
    if len(values)!=storage["count"]:raise ValueError("Node archive length mismatch")
    return values

def main():
    if "--help" in sys.argv or "-h" in sys.argv:return official.main()
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--samples",type=int,required=True)
    parser.add_argument("--methods",choices=["all"],default="all")
    parser.add_argument("--run-dir",type=Path,default=ROOT/"results/bert/bert_sst2")
    parser.add_argument("--output",type=Path)
    args,_=parser.parse_known_args()
    if "--methods" not in sys.argv:sys.argv.extend(["--methods","all"])
    output=(args.output or args.run_dir/"official_protocol"/f"first_{args.samples}_test"/"all").resolve()
    if not output.is_relative_to(ROOT.resolve()):raise ValueError("Output outside integration project")
    output.mkdir(parents=True,exist_ok=True)
    storage_identity(output)
    official.write_json=compact_write
    official.main()  # All attribution, intervention and evaluator math is unchanged.
    if (output/"summary.json").exists():
        from scripts.summarize_official_comparison import summarize
        summarize(output,args.run_dir)

if __name__=="__main__":main()
