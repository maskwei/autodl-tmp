"""Full BERT-SST2 notebook control; all algorithms remain in existing modules."""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import asyncio,json,os,re,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path("/root/autodl-tmp/envs/feature-circuits/bin/python")
WORKER=ROOT/"scripts/full_workflow_worker.py"
CORE=("prepare","train","quality","discover","select")

def read(path,default=None):
    path=Path(path)
    return _bert_paths().loads_result_json(path.read_text()) if path.is_file() else default

def first_field(path,key):
    """Read the first small top-level field without loading GB-scale node tables."""
    decoder=json.JSONDecoder();buffer=""
    with Path(path).open() as stream:
        while len(buffer)<4*1024*1024:
            block=stream.read(65536)
            if not block:break
            buffer+=block
            try:
                start=buffer.index("{")+1
                while buffer[start].isspace():start+=1
                name,end=decoder.raw_decode(buffer,start)
                if name!=key:raise ValueError("Unexpected first field: "+str(name))
                start=buffer.index(":",end)+1
                while buffer[start].isspace():start+=1
                value,_=decoder.raw_decode(buffer,start)
                return value
            except json.JSONDecodeError:continue
    raise ValueError("Preview field incomplete or unexpectedly large")

def core_alive(job):
    pid=job.get("pid")
    if not isinstance(pid,int):return False
    proc=Path("/proc")/str(pid)
    try:
        if proc.joinpath("stat").read_text().split(") ",1)[1].split()[0]=="Z":return False
        args=proc.joinpath("cmdline").read_bytes().split(b"\0")
        return str(WORKER).encode() in args and job["job_file"].encode() in args
    except OSError:return False

class FullWorkflow:
    def __init__(self,options):
        self.options=dict(options)
        if options.get("model","bert")!="bert" or options.get("dataset","sst2")!="sst2":
            raise ValueError("This audited full workflow supports BERT + SST2; it will not silently switch models/datasets")
        from scripts.notebook_training import TrainingNotebook
        overrides=dict(options.get("training_overrides",{}))
        overrides.update(model="bert",dataset="sst2")
        if options.get("checkpoint"):overrides["checkpoint"]=options["checkpoint"]
        self.training=TrainingNotebook({"preset":options.get("preset","full"),
            "allow_training":options.get("allow_training",False),"resume":options.get("resume","auto"),
            "confirm_final":False,"overrides":overrides})
        self.config=self.training.config
        self.samples=options.get("official_samples",1000)
        self.methods=options.get("methods","all")
        if not isinstance(self.samples,int) or self.samples<1:raise ValueError("official_samples must be positive")
        if self.methods not in ("all","original_alti"):raise ValueError("methods must be all/original_alti")
        self.wait=bool(options.get("wait_for_results",True))
        self.refresh=max(1,float(options.get("refresh_seconds",5)))
        self.log_lines=int(options.get("log_lines",16))
        self.run_dir=ROOT/"results/bert/bert_sst2"
        self.state_dir=ROOT/"logs/full_workflow/bert_sst2"
        self.output=self.run_dir/"official_protocol"/f"first_{self.samples}_test"/self.methods
        self._check_compatibility()

    def _manifest(self):return read(self.run_dir/"manifest.json",{})
    def _check_compatibility(self):
        manifest=self._manifest()
        if not manifest:return
        import yaml
        from sfc_alti.config import load_config
        from sfc_alti.io_utils import canonical_hash
        from scripts.sae_resume import config_identity
        parsed=load_config(yaml.safe_load(json.dumps(self.config)))
        pinned=read(ROOT/"logs/bert_sst2_runs"/canonical_hash(parsed)[:16]/"pinned_config.json",{})
        expected=dict(pinned.get("effective_config",parsed))
        if expected["revision"]=="main":expected["revision"]=manifest["config"]["revision"]
        def normalized(value):
            result=dict(config_identity(value));result["activation_floor"]=float(result["activation_floor"])
            return result
        if normalized(expected)!=normalized(manifest["config"]):
            raise ValueError("Notebook training/model configuration differs from existing bert_sst2; no old artifact will be overwritten")
        if self.config.get("experiment_id") not in (None,"bert_sst2"):
            raise ValueError("Use the fixed bert_sst2 identity in this notebook")

    def _layer_dir(self,layer):
        return self.run_dir/"checkpoints"/f"layer_{layer:02d}_{self.config['sae_hook']}"
    def _completion(self,layer):return read(self._layer_dir(layer)/"complete.json",{})
    def _core_ready(self,stage):
        if stage=="prepare":
            check=read(self.run_dir/"real_gpu_alti_preflight.json",{})
            return bool(check.get("passed"))
        if stage in ("train","quality"):
            for layer in self.config["sae_layers"]:
                c=self._completion(layer)
                if not c or not (_bert_paths().result_path(ROOT/c["best_checkpoint"])).exists():return False
                model=self._manifest().get("model",{})
                if c.get("model_fingerprint")!=model.get("model_fingerprint"):
                    raise ValueError("SAE model fingerprint mismatch at layer "+str(layer))
                if stage=="quality" and not c["quality"]["quality_gate_passed"]:return False
            return True
        return (self.run_dir/("candidate_discovery.json" if stage=="discover" else "causal_selection.json")).exists()
    def _official_ready(self,stage):
        identity=read(self.output/"identity.json",{})
        if not identity:return False
        manifest=self._manifest()
        if (identity.get("model_fingerprint")!=manifest.get("model",{}).get("model_fingerprint")
            or identity.get("consider_first_rows")!=self.samples or identity.get("methods")!=self.methods
            or identity.get("split")!="test"):
            raise ValueError("Official output model/data identity differs from notebook")
        if stage=="attribute":return (self.output/"sample_alignment.json").exists()
        return (self.output/("comparison_summary.json" if self.methods=="all" else "summary.json")).exists()

    def _core_job(self):
        latest=read(self.state_dir/"latest_job.json",{})
        return read(latest.get("job_file",""),{}) if latest else {}
    def _start_core(self,stage):
        import fcntl
        from scripts.notebook_training import atomic_json
        self.state_dir.mkdir(parents=True,exist_ok=True)
        with (self.state_dir/"launch.lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            old=self._core_job()
            progress=read(Path(old["job_dir"])/"progress.json",{}) if old else {}
            if core_alive(old) and progress.get("status") not in ("completed","failed","stopped","interrupted"):return old
            source=self.state_dir/"source_config.json";atomic_json(source,self.config)
            base=self.state_dir/"jobs"/stage
            number=len(list(base.glob("session_*")))+1
            directory=base/f"session_{number:06d}";directory.mkdir(parents=True)
            job_file=directory/"job.json"
            job={"job_id":f"{stage}/session_{number:06d}","job_file":str(job_file),
                "job_dir":str(directory),"config_path":str(source),"action":stage,
                "resume":self.options.get("resume","auto"),"resume_runtime":True,
                "allow_training":bool(self.options.get("allow_training",False)),
                "status":"starting","pid":None,"created_at":time.time()}
            atomic_json(job_file,job)
            env=os.environ.copy();env.update(PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2")
            with (directory/"console.log").open("ab",buffering=0) as log:
                child=subprocess.Popen([str(PYTHON),"-B","-u",str(WORKER),"--job",str(job_file)],
                    cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            job["pid"]=child.pid;atomic_json(job_file,job)
            atomic_json(self.state_dir/"latest_job.json",{"job_file":str(job_file)})
            return job

    async def _monitor_core(self,job):
        from IPython.display import clear_output,display
        from scripts.notebook_training import tail
        while True:
            state=read(Path(job["job_dir"])/"progress.json",job)
            clear_output(wait=True)
            display({"阶段":job["action"],"状态":state.get("status"),"PID":job["pid"],
                "训练进度":state.get("training"),"工作进度":state.get("work"),"消息":state.get("message")})
            print(tail(Path(job["job_dir"])/"console.log",self.log_lines))
            if state.get("status")=="completed":return
            if state.get("status") in ("failed","stopped","interrupted") or not core_alive(job):
                raise RuntimeError(f"Workflow stage failed; inspect {job['job_dir']}/console.log")
            await asyncio.sleep(self.refresh)

    async def run(self,stage):
        self._check_compatibility()
        if stage in CORE:
            if self._core_ready(stage):
                print(stage+": 复用已有产物");return self.overview_table()
            index=CORE.index(stage)
            if index and not self._core_ready(CORE[index-1]):
                await self.run(CORE[index-1])
                if not self._core_ready(CORE[index-1]):return self.overview_table()
            if stage=="train" and not self.options.get("allow_training",False):
                raise RuntimeError("Missing SAE checkpoints. Set allow_training=True only when ready to train.")
            job=self._start_core(stage)
            if self.wait:
                await self._monitor_core(job)
                if job["action"]!=stage and not self._core_ready(stage):return await self.run(stage)
                if not self._core_ready(stage):raise RuntimeError("Stage finished without expected artifact: "+stage)
            return self.overview_table()
        if stage not in ("attribute","evaluate"):raise ValueError("Unknown workflow stage")
        if self.methods=="all" and not self._core_ready("select"):
            await self.run("select")
            if not self._core_ready("select"):return self.overview_table()
        if stage=="evaluate" and not self._official_ready("attribute"):
            await self.run("attribute")
            if not self._official_ready("attribute"):return self.overview_table()
        if self._official_ready(stage):return self.overview_table()
        from scripts import notebook_official_protocol as official
        while not self._official_ready(stage):
            job=official.start(self.samples,self.methods,stage=stage)
            if not self.wait:return self.progress_table()
            from IPython.display import clear_output,display
            from scripts.notebook_training import tail
            while official.alive(job["pid"],self.output) and not self._official_ready(stage):
                clear_output(wait=True);display(self.progress_table())
                print(tail(job["log"],self.log_lines));await asyncio.sleep(self.refresh)
            if self._official_ready(stage):break
            previous=job.get("stage","all")
            if previous in ("all",stage):
                raise RuntimeError("Official task exited before stage completion: "+job["log"])
        return self.overview_table()

    def environment_table(self):
        import sys,importlib.metadata as md,torch,pandas as pd
        rows=[("Python",sys.executable),("Expected Python",str(PYTHON)),
              ("CUDA",torch.cuda.is_available())]
        for name in ("torch","transformers","datasets","dictionary-learning"):
            try:version=md.version(name)
            except md.PackageNotFoundError:version="未找到"
            rows.append((name,version))
        rows.extend((f"GPU {i}",torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count()))
        return pd.DataFrame(rows,columns=["项目","当前值"])

    def model_table(self):
        import pandas as pd
        m=self._manifest().get("model",{})
        values={"模型":self.config["model"],"任务数据集":self.config["dataset"],
          "Checkpoint":m.get("checkpoint",self.config["checkpoint"]),
          "固定 revision":m.get("resolved_revision","prepare阶段固定"),
          "Tokenizer":m.get("tokenizer","prepare阶段读取"),"Tokenizer来源":m.get("checkpoint",self.config["checkpoint"]),
          "标签映射":json.dumps(m.get("class_to_dataset_label",self.config.get("class_to_dataset_label")),ensure_ascii=False),
          "Transformer层数":m.get("layers"),"隐藏维度":m.get("hidden_size"),
          "模型权重SHA256":m.get("weights_sha256"),"词表SHA256":m.get("vocabulary_sha256"),
          "原BERT验证准确率":self._manifest().get("original_validation_accuracy"),
          "训练状态":"BERT冻结，仅训练SAE","SAE hook":self.config["sae_hook"]}
        return pd.DataFrame(values.items(),columns=["项目","实际配置/身份"])

    def dataset_table(self):
        import pandas as pd
        m=self._manifest();counts=m.get("split_counts",{});corpus=m.get("training_corpus",{})
        general=corpus.get("general_training_rows")
        primary=counts.get("train")
        if primary is not None and general is not None:primary-=general
        alignment=read(self.output/"sample_alignment.json",{})
        official_count=len(alignment["included"]) if "included" in alignment else self.samples
        rows=[
         ("SAE训练","SST2","GLUE train",primary if primary is not None else self.config["train_samples"],"训练侧独立划分"),
         ("SAE辅助语料","WikiText-2",str(corpus.get("general_corpus",self.config.get("general_corpus"))),general,"仅train；去重后数量"),
         ("SAE质量/验证","SST2","GLUE train-derived validation",counts.get("validation"),f"SAE质量使用前{self.config['sae_validation_samples']}条"),
         ("候选特征发现","SST2","GLUE train-derived discovery",counts.get("discovery",self.config["discovery_samples"]),"与训练/因果验证分离"),
         ("真实因果验证","SST2","GLUE train-derived causal_validation",counts.get("causal_validation",self.config["causal_samples"]),"固定特征集合；不使用官方test筛选"),
         ("官方归因与Comp/Suff","SST2","GLUE test",official_count,"原顺序前N条，>200 Token跳过，不补足")]
        return pd.DataFrame(rows,columns=["阶段","数据集","划分/来源","数量","用途/规则"])

    def parameters_table(self):
        import pandas as pd
        m=self._manifest().get("model",{});hidden=m.get("hidden_size")
        keys=["sae_type","sae_layers","sae_hook","sae_steps","sae_expansion","sae_batch_size",
              "sae_lr","sae_l1","warmup_steps","sparsity_warmup_steps","resample_steps",
              "buffer_tokens","model_batch_size","validation_interval","sae_validation_samples","seed"]
        values=[(k,self.config[k]) for k in keys]
        values.extend([("dictionary_size",hidden*self.config["sae_expansion"] if hidden else "prepare后读取"),
          ("official_test_prefix",self.samples),("comparison_methods",self.methods),
          ("training_allowed",bool(self.options.get("allow_training",False))),
          ("resume",self.options.get("resume","auto")),
          ("CI","95% percentile bootstrap; seed and repetitions from original config")])
        return pd.DataFrame(values,columns=["参数","当前值"])

    def overview_table(self):
        import pandas as pd
        specs=[("prepare","模型/数据/ALTI检查","real_gpu_alti_preflight.json"),
         ("train","SAE训练或加载","checkpoints/"),("quality","SAE质量检查","sae_quality.json"),
         ("discover","SFC候选特征发现","candidate_discovery.json"),
         ("select","单特征真实消融与筛选","causal_selection.json"),
         ("attribute","六方法官方test输入归因","attributions/ + sample_alignment.json"),
         ("evaluate","官方Comp/Suff与置信区间","comparison.csv")]
        rows=[]
        for stage,label,artifact in specs:
            ready=self._core_ready(stage) if stage in CORE else self._official_ready(stage)
            status="已完成/复用" if ready else "待执行"
            if stage=="attribute" and not ready and self.output.exists():
                n=len(list((self.output/"attributions").glob("sample_*.json")))
                if n:status=f"进行中：{n}/{self.samples}"
            rows.append({"阶段":stage,"说明":label,"状态":status,"产物":artifact})
        return pd.DataFrame(rows)

    def progress_table(self):
        import pandas as pd
        from scripts import notebook_official_protocol as official
        job=read(self.output/"notebook_job.json",{})
        rows=[("模型",self.config["model"]),("数据集/划分","SST2 / GLUE test"),
          ("方法",self.methods),("PID",job.get("pid")),
          ("进程存活",official.alive(job.get("pid"),self.output)),
          ("已保存归因",len(list((self.output/"attributions").glob("sample_*.json")))),
          ("考虑前N条",self.samples),("归因阶段完成",self._official_ready("attribute")),
          ("评价/CI完成",self._official_ready("evaluate")),("日志",job.get("log"))]
        return pd.DataFrame(rows,columns=["项目","状态"])

    def sae_table(self):
        import pandas as pd
        rows=[]
        for layer in self.config["sae_layers"]:
            c=self._completion(layer);q=c.get("quality",{});r=q.get("reconstruction",{})
            status=read(self._layer_dir(layer)/"resume_status.json",{})
            rows.append({"layer":layer,"hook":self.config["sae_hook"],"completed":bool(c),
                "saved_updates":c.get("trainer_config",{}).get("steps",status.get("completed_steps")),
                "total_updates":self.config["sae_steps"],"MSE":r.get("mse"),
                "VE":r.get("variance_explained"),"L0":q.get("l0"),"alive":q.get("alive_features"),
                "agreement":q.get("prediction_agreement"),"CE_change":q.get("ce_change"),
                "original_accuracy":q.get("original_accuracy"),
                "reconstructed_accuracy":q.get("reconstructed_accuracy"),
                "accuracy_change":q.get("accuracy_change"),
                "CLS_MSE":q.get("cls_reconstruction",{}).get("mse"),
                "CLS_VE":q.get("cls_reconstruction",{}).get("variance_explained"),
                "quality_passed":q.get("quality_gate_passed"),
                "trainer_seed":c.get("trainer_config",{}).get("seed"),
                "checkpoint":c.get("best_checkpoint",str(self._layer_dir(layer)/"latest.pt"))})
        return pd.DataFrame(rows)

    def features_table(self,limit=12):
        import pandas as pd
        path=self.run_dir/"feature_effects.csv"
        if not path.exists():return pd.DataFrame([{"状态":"因果筛选尚未完成"}])
        frame=pd.read_csv(path)
        cols=[k for k in ("layer","feature_id","mean_effect","ci_low","ci_high","direction","firing_frequency") if k in frame]
        return frame.assign(_abs=frame["mean_effect"].abs()).sort_values("_abs",ascending=False)[cols].head(limit)

    def feature_sets_table(self):
        import pandas as pd
        path=self.run_dir/"causal_selection.json"
        if not path.exists():return pd.DataFrame([{"状态":"特征集合尚未产生"}])
        sets=first_field(path,"feature_sets")
        rows=[]
        for layer in self.config["sae_layers"]:
            rows.append({"layer":layer,**{name:len(layers.get(str(layer),[])) for name,layers in sets.items()}})
        return pd.DataFrame(rows)

    def methods_table(self):
        import pandas as pd
        return pd.DataFrame([
         ("original_alti","官方 ours：L1贡献归一化 + 跨层传播"),
         ("all_feature_alti","预定义候选域全部特征 + D2融合；不是整本字典"),
         ("random_feature_alti","相同D2融合，替换为已固定随机特征集合"),
         ("activation_matched_alti","相同D2融合，替换为激活匹配集合"),
         ("sfc_gated_alti","D1：真实因果效应指导Token贡献加权"),
         ("feature_conditioned_alti","D2：因果特征编码方向条件化；近似传播")],
         columns=["method","计算含义"])

    def token_table(self,index=0,limit=24):
        import pandas as pd
        path=self.output/"attributions"/f"sample_{index:05d}.json"
        if not path.exists():return pd.DataFrame([{"状态":"该样本尚未完成归因","dataset_index":index}])
        record=read(path);tokens=record["tokens"]
        columns={"position":list(range(len(tokens))),"token":tokens}
        for name,value in record["methods"].items():columns[name]=value["scores"]
        return pd.DataFrame(columns).head(limit)

    def comparison_table(self):
        import pandas as pd
        path=self.output/"comparison_summary.json"
        if not path.exists():return pd.DataFrame([{"状态":"官方评价/置信区间计算中，尚无完整比较表","结果目录":str(self.output)}])
        value=read(path)
        return pd.DataFrame(value["table"]).set_index("method").round(6)

    def paths_table(self):
        import pandas as pd
        paths={"实验根目录":self.run_dir,"官方协议输出":self.output,
            "实时日志":self.output/"console.log","对比CSV":self.output/"comparison.csv",
            "对比JSON":self.output/"comparison_summary.json","官方Comp概率":self.output/"data/AUPC/bert_sst2_comp_bins.json",
            "官方Suff概率":self.output/"data/AUPC/bert_sst2_suff_bins.json","逐样本归因":self.output/"attributions"}
        return pd.DataFrame([{"产物":k,"路径":str(v),"已存在":v.exists()} for k,v in paths.items()])

    def protocol_table(self):
        import pandas as pd
        identity=read(self.output/"identity.json",{})
        rows=[
            ("checkpoint",identity.get("checkpoint",self.config["checkpoint"])),
            ("split","GLUE / SST2 / test（官方原始顺序）"),
            ("consider_first_rows",self.samples),
            ("max_length","200，含CLS/SEP；超长跳过且不补足"),
            ("ranking","官方dense rank；仅移除边界CLS/SEP"),
            ("perturbation","按排名删除/保留正文Token；保留原顺序后补CLS/SEP"),
            ("bins",identity.get("bins",[0,0.01,0.05,0.1,0.2,0.5])),
            ("rounding","ceil；不同比例得到相同Token数时保留重复点"),
            ("target_class","原模型原输入的预测类别，在全部扰动中固定"),
            ("probability_envelope","Comp running min；Suff从空正文起running max"),
            ("aggregation",identity.get("aggregation","官方evaluation.ipynb：五个非零比例概率下降之和 / 6")),
            ("confidence_interval",f"95% bootstrap，seed={self.config['seed']}，repetitions={self.config['bootstrap_repetitions']}"),
            ("interpretation","Comp越高越好；Suff越低越好；delta相对同批original_alti"),
        ]
        return pd.DataFrame(rows,columns=["协议项","固定规则"])

    def ranking_table(self,index=0):
        import pandas as pd
        path=self.output/"attributions"/f"sample_{index:05d}.json"
        if not path.exists():return pd.DataFrame([{"状态":"该样本尚未归因"}])
        record=read(path);rows=[]
        for method,m in record["methods"].items():
            rows.append({"method":method,"target_class":record["target_class"],
                "original_probability":record["original_probability"],
                "ranking_changed":m.get("ranking_changed"),"Spearman":m.get("spearman_vs_original"),
                "top_k_jaccard":m.get("top_k_jaccard_vs_original"),
                "top_k_tokens":" ".join(m.get("top_k_tokens",[])),
                "runtime_seconds":m.get("runtime_seconds")})
        return pd.DataFrame(rows).set_index("method")

    def show_training_curves(self,layer=None):
        import matplotlib.pyplot as plt
        if layer is None:layer=self.config["sae_layers"][0]
        if layer not in self.config["sae_layers"]:raise ValueError("curve_layer is not a configured SAE layer")
        completion=self._completion(layer)
        base=(_bert_paths().result_path(ROOT/completion["best_checkpoint"])).parent if completion else self._layer_dir(layer)
        rows=read(base/"training_log.json",[])
        if not rows:
            print("该层尚无训练日志；训练开始后重跑本单元格。");return
        fig,axes=plt.subplots(1,2,figsize=(11,3.6),constrained_layout=True)
        steps=[r["step"]+1 for r in rows]
        axes[0].plot(steps,[r["validation_mse"] for r in rows],color="#2463A6")
        axes[0].set(xlabel="Optimizer updates",ylabel="Validation MSE",yscale="log",
                    title=f"BERT-SST2 SAE layer {layer}: reconstruction")
        axes[1].plot(steps,[r["l0"] for r in rows],color="#B05226")
        axes[1].set(xlabel="Optimizer updates",ylabel="L0 (active features / token)",
                    title=f"BERT-SST2 SAE layer {layer}: sparsity")
        for ax in axes:
            ax.grid(alpha=0.2);ax.spines[["top","right"]].set_visible(False)
        plt.show()
        return fig

    def show_comp_suff_curves(self):
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
        directory=self.output/"data/AUPC"
        comp=read(directory/"bert_sst2_comp_bins.json",{})
        suff=read(directory/"bert_sst2_suff_bins.json",{})
        if not self._official_ready("evaluate") or not comp or not suff:
            print("本批次官方Comp/Suff未全部完成；完成后重跑本单元格显示真实曲线。");return
        identity=read(self.output/"identity.json")
        bins=np.array(identity["bins"],dtype=float)
        reference="ours"
        p0=np.asarray(comp[reference],dtype=float)[:,0]
        names={"ours":"original_alti"}
        names.update({m:m for m in comp if m!="ours"})
        fig,axes=plt.subplots(1,2,figsize=(12,4.2),constrained_layout=True)
        colors=plt.get_cmap("tab10").colors
        for i,(method,label) in enumerate(names.items()):
            for ax,curves in zip(axes,(comp,suff)):
                values=np.asarray(curves[method],dtype=float)
                if values.shape!=(len(p0),len(bins)):raise ValueError("Official curve/sample alignment differs")
                means=(p0[:,None]-values).mean(axis=0)
                ax.plot(bins,means,marker="o",markersize=4,label=label,color=colors[i%len(colors)])
        axes[0].set(title=f"Official Comp (higher is better), n={len(p0)}",
                    xlabel="Fraction removed",ylabel="Mean original-class probability drop")
        axes[1].set(title=f"Official Suff (lower is better), n={len(p0)}",
                    xlabel="Fraction retained",ylabel="Mean original-class probability drop")
        for ax in axes:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=0.2);ax.spines[["top","right"]].set_visible(False)
        axes[1].legend(fontsize=8,loc="upper right")
        plt.show()
        return fig

    def noop_table(self):
        import pandas as pd
        reports=read(self.run_dir/"sae_quality.json",[])
        return pd.DataFrame([{"layer":r["layer"],**r.get("noop",{})} for r in reports])
