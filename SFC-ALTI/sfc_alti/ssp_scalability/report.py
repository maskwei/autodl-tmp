"""Only observed times enter the budget curves. Each stage has its own denominator."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from .config import read, REPS


def finish(fig,folder,name):
    fig.tight_layout()
    fig.savefig(folder/f"{name}.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def draw(cfg,t):
    root = cfg.out/"figures"
    colors = ["#e3e6eb","#bc5959","#5387ab","#edb743","#268465"]
    labels = ["unknown","neither","Dense","SAE","both"]
    matrix = t["feasibility_matrix"]
    for stage,grid in matrix.groupby("stage"):
        folder = root/stage
        folder.mkdir(parents=True,exist_ok=True)
        tasks = t["tasks"]
        done = tasks[(tasks.stage==stage)&(tasks.status=="complete")]
        paired = t["paired_comparisons"]
        paired = paired[(paired.stage==stage)&(paired.dense_status=="complete")&(paired.sae_status=="complete")]
        for idx,x,y,title in (
            (1,"length","players","Total players"),
            (2,"length","states","Forward states"),
            (3,"length","seconds","Attribution time (s)"),
            (4,"depth","seconds","Attribution time (s)"),
            (5,"length","speedup","Dense / SAE runtime"),
            (6,"length","peak_mb","Peak allocated GPU memory (MiB)")):
            data = paired if idx==5 else done
            if data.empty:
                continue
            fig,ax = plt.subplots(figsize=(7,4))
            by = ["target"] if x=="depth" else ["depth"]
            if idx!=5:
                by.append("rep")
            for group,g in data.groupby(by):
                series = g.groupby(x)[y].median()
                ax.plot(series.index,series.values,"o-",label=str(group))
            ax.set(xlabel=x,ylabel=title,title=stage+" | observed medians")
            ax.legend(fontsize=7,ncol=2)
            finish(fig,folder,f"fig{idx:02d}_{y}")
        cov = t["budget_coverage"]
        c = cov[cov.stage==stage].sort_values("budget")
        fig,ax = plt.subplots(figsize=(7,4))
        for field in (*REPS,"gain"):
            b = c.budget.to_numpy()
            lo,hi = (c[field+k].to_numpy() for k in ("_lo","_hi"))
            ax.plot(b,lo,"o-",label=field)
            ax.fill_between(b,lo,hi,alpha=.13)
        ax.set(xscale="log",ylim=(-.03,1.03),xlabel="Budget (s)",ylabel="Fraction",
               title=stage+" | lower bounds and uncertainty from missing runs")
        ax.legend()
        finish(fig,folder,"fig09_coverage")
        # One row per source and length so mixed outcomes are never majority-voted.
        for seed,g in grid.groupby("seed_index"):
            fig,axes = plt.subplots(2,2,figsize=(12,max(6,g.key.nunique()*.5)))
            for ax,b in zip(axes.flat,(600,1800,3600,7200)):
                z = g[g.budget==b].copy()
                if z.empty:
                    ax.set_visible(False)
                    continue
                z["code"] = z.category.map(dict(zip(labels,range(5))))
                p = z.pivot(index=["length","key"],columns="depth",values="code").fillna(0)
                ax.imshow(p.values,cmap=ListedColormap(colors),vmin=-.5,vmax=4.5,aspect="auto")
                ax.set_xticks(range(len(p.columns)),p.columns)
                ax.set_yticks(range(len(p)),[f"{n} {key}" for n,key in p.index],fontsize=7)
                ax.set(title=f"{stage} | {b} s",xlabel="Depth")
            fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],
                       loc="upper center",ncol=5,bbox_to_anchor=(.5,1.04))
            finish(fig,folder,f"fig08_feasibility_s{seed}")
    profile = t["bottleneck"]
    if not profile.empty:
        cols = ["player_s","construction_s","transformer_s","encoding_s","topk_s",
                "projection_decode_s","aggregation_s","other_s"]
        ax = profile.set_index(["length","rep","layer"])[cols].plot.bar(stacked=True,figsize=(13,5))
        ax.set(ylabel="Seconds",title="Synchronized profile only")
        finish(ax.figure,root,"fig07_profile")
    errors = t["prediction_errors"]
    if not errors.empty:
        fig,ax = plt.subplots()
        for rep,g in errors.groupby("rep"):
            ax.scatter(g.predicted_s,g.actual_s,label=rep)
        upper = max(errors.predicted_s.max(),errors.actual_s.max())
        ax.plot([0,upper],[0,upper],"k--")
        ax.legend()
        ax.set(xlabel="Predicted seconds",ylabel="Measured seconds")
        finish(fig,root,"fig10_prediction")


def report(cfg,t):
    draw(cfg,t)
    primary = t["budget_coverage"]
    primary = primary[primary.budget==cfg.primary]
    errors = t["prediction_errors"]
    pending = t["pending_tasks"]
    lines = ["# SSP 43 · 计算可行性", "", f"GPU {read(cfg.out/'environment.json')['gpu']}",
             f"主预算 {cfg.primary} 秒。分阶段报告。未知项按上下界处理。", "",
             "单次传播的深度快照相互关联。Pilot 与 formal 的首条前缀来自同一评论。",
             "归因用时不含干预评价和检查点写盘。预测与性能分析不进入预算统计。",
             "内部删除 NMAE 仅作诊断，不能替代输入忠实性评价。", "",
             "~~~",primary.to_string(index=False),"~~~","", "## 后续调度"]
    if not errors.empty:
        lines.append(f"预测相对误差中位数 {errors.relative_error.median():.1%}。")
        if errors.relative_error.median()>.3:
            lines.append("先执行 refine 增加 L8、L7 探测，再更新成本。")
    if not pending.empty:
        todo = pending[pending.status.isin(["pending","interrupted","error"])]
        todo = todo[~todo.stage.isin(["refine","profile"])].sort_values(["priority","depth"])
        lines += ["以下按任务列出，不能将共享前缀各深度耗时直接相加。","~~~",
                  todo[["name","depth","estimated_s","status"]].head(16).to_string(index=False),"~~~"]
    lines.append("完整预算、样本级状态、配对差异与成本见 summary/。")
    (cfg.out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines))
