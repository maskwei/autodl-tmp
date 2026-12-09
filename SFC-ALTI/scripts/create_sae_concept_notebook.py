"""Create a thin Notebook; all computations stay in existing shared modules."""
import argparse
from pathlib import Path
import nbformat as nbf


def build(target, overrides=None):
    cells = []
    def md(s): cells.append(nbf.v4.new_markdown_cell(s))
    def code(s): cells.append(nbf.v4.new_code_cell(s))
    md('''# BERT + 已有 SAE：共用工作流

在配置单元修改模型、数据、SAE 来源、输出目录和运行预算；计算均调用项目现有方法，不训练 SAE 或分类器。

各阶段状态、停止原因和已完成指标从输出文件读取。再次运行会读取已有结果；修改实验设置必须使用新的 `EXPERIMENT`。''')
    code('''from pathlib import Path
import os, sys, json, time
import pandas as pd
from IPython.display import display, clear_output, Image

# 唯一实验配置入口。
PROJECT = Path('/root/autodl-tmp/SFC-ALTI')
DATASET = 'imdb'
CHECKPOINT = 'textattack/bert-base-uncased-imdb'
REVISION = 'c70b9f391af2067f7eff69a03940218bba9b8d39'
SOURCE = PROJECT / 'results/bert/bert_sst2_mixed_sst2_imdb_yelp_wikitext2'
PARTITIONS_PATH = SOURCE / 'data_partitions.json'
PROFILE_PATH = SOURCE / 'sfc/sst2/analysis/method_frozen.json'  # 共用算法与冻结门槛
EXPERIMENT = 'bert_imdb_reuse_mixed_sae_20261024_v1'
OUTPUT = PROJECT / 'results' / ('bert' if str(EXPERIMENT).startswith('bert_') else '.') / EXPERIMENT
NOTEBOOK = PROJECT / 'notebooks/bert_imdb/09_BERT_IMDB_Reuse_Mixed_SAE.ipynb'
STAGE = 'all'  # all / quality / baseline / analyze
TOP_K = 32
CANDIDATE_FEATURES = 256
SAE_VALIDATION_SAMPLES = 128
DISCOVERY_SAMPLES = 128
CAUSAL_SAMPLES = 128
DEV_SAMPLES = 256
FORMAL_LIMIT = None  # 整数则按原冻结顺序截取；None 使用全部
IG_STEPS = 100
IG_MAX_STEPS = 6400
IG_INTERNAL_BATCH_SIZE = 10
WATCH_SECONDS = 0  # 60 可短时刷新；也可重运行进度单元
RUN_NODE_DIAGNOSTIC = False  # True 才执行独立的开发集 K 扫描
DIAGNOSTIC_K_VALUES = [32, 64, 128, 256]
DIAGNOSTIC_ALL_FEATURES = True
SEARCH_K_VALUES = None  # 例如 [32,64,128,256]；None 为单个 K 的原流程
SEARCH_REUSE_RUN = PROJECT / 'results/bert/bert_imdb_reuse_mixed_sae_20261024_v1'
CONFIRMATION_POOL = PROJECT / 'cache/huggingface/hub/datasets--stanfordnlp--imdb/snapshots/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/plain_text/test-00000-of-00001.parquet'
CONFIRMATION_POOL_SHA256 = 'b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da'
CONFIRMATION_START = 1000
CONFIRMATION_SAMPLES = 256

CONFIG = dict(project=str(PROJECT), dataset=DATASET, checkpoint=CHECKPOINT, revision=REVISION,
              source=str(SOURCE), output=str(OUTPUT), partitions_path=str(PARTITIONS_PATH),
              profile_path=str(PROFILE_PATH), notebook=str(NOTEBOOK), stage=STAGE,
              parameters=dict(top_k=TOP_K, candidate_features=CANDIDATE_FEATURES,
                  sae_validation_samples=SAE_VALIDATION_SAMPLES, discovery_samples=DISCOVERY_SAMPLES,
                  causal_samples=CAUSAL_SAMPLES, dev_samples=DEV_SAMPLES, formal_limit=FORMAL_LIMIT,
                  ig_steps=IG_STEPS, ig_max_steps=IG_MAX_STEPS, ig_internal_batch_size=IG_INTERNAL_BATCH_SIZE))
if SEARCH_K_VALUES is not None:
    CONFIG['search'] = dict(k_values=SEARCH_K_VALUES, reuse_run=str(SEARCH_REUSE_RUN),
        confirmation_pool=str(CONFIRMATION_POOL), confirmation_pool_sha256=CONFIRMATION_POOL_SHA256,
        confirmation_start=CONFIRMATION_START, formal_prefix=1000, confirmation_samples=CONFIRMATION_SAMPLES,
        text_column='text', label_column='label', classifier_training_exposure='official held-out IMDB test split')
# 自动快照读取后台任务实际冻结的配置。
if os.environ.get('SFC_SHARED_CONFIG'):
    CONFIG = json.loads(Path(os.environ['SFC_SHARED_CONFIG']).read_text())
PROJECT, OUTPUT, SOURCE = [Path(CONFIG[k]) for k in ('project','output','source')]
DATASET = CONFIG['dataset']
sys.path.insert(0, str(PROJECT / 'scripts'))
import importlib, sae_concept_workflow as shared_workflow
shared_workflow = importlib.reload(shared_workflow)
session = shared_workflow.Workflow(CONFIG)
CONFIG = session.config
REPORT_ONLY = os.environ.get('SFC_WORKFLOW_REPORT_ONLY') == '1'
display(pd.DataFrame([{'setting': k, 'value': str(v)} for k,v in CONFIG.items() if k != 'parameters']))
display(pd.DataFrame([CONFIG['parameters']]))''')
    md('''## 启动或读取结果

后台进程在关闭网页后继续运行，完成后保存结果 Notebook。同一配置附着已有任务或读取已完成结果。门槛失败会明确保存，不自动重训或降低门槛。''')
    code('''job = session.status() if REPORT_ONLY else session.start()
print('动作:', job.get('action', '仅查看结果'), '| 状态:', job['state'])
print('输出:', OUTPUT)''')
    md('## 阶段进度与停止原因')
    code('''def show_progress():
    info = session.status()
    print('状态:', info['state'], '| 阶段:', info.get('stage','-'))
    print('SAE 验证:', info['completed_layers'], '/ 12')
    print('独立节点验证:', info['node_validation_completed'], '/', CONFIG['parameters']['dev_samples'])
    if info.get('search_progress'):
        print('候选数 / K 比较:', info['search_progress'])
    if info.get('search_decision') is not None:
        print('冻结的 K 决策:', info['search_decision']['selected_k'])
    if info.get('stage') in ('feature_discovery','causal_feature_selection'):
        print('当前样本:', info.get('completed_samples',0), '/', info.get('expected_samples','?'))
    display(pd.DataFrame([{'stage': k, 'state': v} for k,v in info['stage_status'].items()]))
    if info.get('formal_progress'):
        print('正式 IG:', info['formal_progress'])
    if info.get('stop_details'):
        stop = info['stop_details']
        print(stop['message'])
        display(pd.DataFrame(stop['observed']))
        print('失败项:', stop['reasons'])
        print('固定折失败表示该折 F 低于门槛，不表示程序崩溃。')
    elif info.get('blocked_reason'):
        print('门槛停止原因:', info['blocked_reason'])
    if info.get('error'):
        print('运行异常:', info['error'])

deadline = time.monotonic() + WATCH_SECONDS
while True:
    if WATCH_SECONDS: clear_output(wait=True)
    show_progress()
    if time.monotonic() >= deadline or session.status()['state'] in ('complete','completed_with_failed_gates','failed','stage_complete'):
        break
    time.sleep(5)''')
    md('''## 数据与适用范围

读取冻结的互不重叠分区，保持原顺序和长度≤200 规则，不打乱、不补足。下面显示实际计数和类别覆盖；正式结果只代表该冻结分区。重建验证、独立节点验证、正式测试各自统计。''')
    code('''path = OUTPUT / 'data_protocol.json'
if path.exists():
    protocol = json.loads(path.read_text())
    display(pd.DataFrame([{'split': k, 'N': v} for k,v in protocol['counts'].items()]))
    print('正式测试标签:', protocol['test_label_counts'])
    print('冻结顺序:', protocol.get('order','查看 data_protocol.json'))
    if any(n == 0 for n in protocol['test_label_counts'].values()):
        print('此测试分区未覆盖两个类别，不能作为均衡总体评价。')
    print('SAE 跨 checkpoint 复用:', protocol['cross_checkpoint_transfer'])
else:
    print('样本身份尚未准备。')''')
    md('''## 12 层 SAE 重建质量

纯重建要求解释方差≥0.7、预测保持≥0.95、CE 增加≤0.1。另做重建＋误差 no-op 检查。通过重建不保证 Top-K 节点的决策恢复也通过。''')
    code('''path = OUTPUT / 'sae_transfer_quality.csv'
if path.exists(): display(pd.read_csv(path))
path = OUTPUT / 'sae_transfer_gate.json'
if path.exists(): print(json.loads(path.read_text()))
path = OUTPUT / 'figures/sae_transfer_quality.png'
if path.exists(): display(Image(filename=str(path)))''')
    md('''## 节点验证 → 因果权重 → Concept IG

Layer11 / CLS 选择、随机与匹配对照、Stage A/B 和积分检查均调用共用方法。不同分类器重新选择特征并拟合权重，不复用旧分类器的选择结果。

节点 F = `(margin_C − margin_empty) / (margin_original − margin_empty)`，以样本均值计算比值。总体 F≥0.8、各类 F≥0.7、各固定折 F≥0.7。节点 Completeness 是补集残留比例，与 Token Comp/Suff 分开报告。''')
    code('''analysis = OUTPUT / 'sfc' / DATASET / 'analysis'
for name in ('stage_a_gate.json','stage_b_gate.json','preflight_gate.json'):
    path = analysis / name
    if path.exists():
        gate = json.loads(path.read_text())
        print(name, 'PASS' if gate.get('passed') else 'FAIL', gate.get('reasons',''))
    else:
        print(name, '尚未执行 / 受上游门槛控制')
path = analysis / 'layer11_validation.csv'
if path.exists():
    frame = pd.read_csv(path)
    display(frame[(frame.method == 'selected') & (frame.error_mode == 'default')][
        ['group','n','faithfulness','completeness','prediction_agreement']])
path = analysis / 'layer11_fixed_folds.csv'
if path.exists(): display(pd.read_csv(path))
path = analysis / 'cls_feature_effects_and_weights.csv'
if path.exists(): display(pd.read_csv(path))''')
    md('''## 可选：开发集上的特征数诊断

复用已有候选排序、原 SAE、固定参考均值和同一干预函数，检查不同 K 及保留全部 SAE 特征的恢复能力。不重新发现特征、不拟合权重、不计算正式测试，也不改原门槛或原结果。该曲线用于诊断，不能把挑出的 K 当作已经独立验证通过。

配置单元的 `RUN_NODE_DIAGNOSTIC=True` 才会执行；默认只展示最近已完成的诊断。保留全部 SAE 特征的条件使用同一个 mean-error 基线，不是严格数学上界。''')
    code('''if RUN_NODE_DIAGNOSTIC and not REPORT_ONLY:
    diagnostic = shared_workflow.diagnose_node_counts(CONFIG, DIAGNOSTIC_K_VALUES, DIAGNOSTIC_ALL_FEATURES)
else:
    completed = [p for p in OUTPUT.parent.glob(OUTPUT.name + '_node_count_diagnostic_*') if (p / 'summary.json').exists()]
    diagnostic = max(completed, key=lambda p:p.name) if completed else None
if diagnostic is not None:
    print('独立开发集诊断:', diagnostic)
    curve = pd.read_csv(diagnostic / 'node_count_curve.csv')
    display(curve[['condition','K','group','n','faithfulness','completeness',
                   'faithfulness_ci_low','faithfulness_ci_high']])
else:
    print('尚无已完成的特征数诊断；可在配置单元开启。')''')
    md('''## 候选池扩展与独立确认

开启 `SEARCH_K_VALUES` 后，共用后台程序扩大候选池并在训练侧重新测量干预。复用完整 discovery 分数、已验证的重建指标和原始 ALTI，不重训。开发集比较所有预设 K（各自重新生成相同大小的随机/匹配对照），选择通过全部原门槛的最小 K。独立确认样本在比较前冻结，来自官方 test 未使用的后段，排除既有所有分区及正式评价前缀。

选定后只确认一次；失败即停止，不在确认集换 K。正式 IG 仅在确认、权重和积分检查全部通过后执行。原正式评价分区不参与选 K。下面的开发集曲线不等于独立确认通过。''')
    code('''search_folder = OUTPUT / 'search'
path = search_folder / 'K_comparison.csv'
if path.exists():
    grid = pd.read_csv(path)
    display(grid[['K','group','n','faithfulness','completeness','gate_passed']])
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11,3.6), layout='constrained')
    for group, color, marker, style in [('overall','#222222','o','-'),('negative','#bf6526','s','--'),('positive','#2879a8','^',':')]:
        selected = grid[grid.group == group].sort_values('K')
        for ax, metric in zip(axes, ['faithfulness','completeness']):
            low = selected[metric] - selected[metric+'_ci_low']
            high = selected[metric+'_ci_high'] - selected[metric]
            ax.errorbar(selected.K, selected[metric], yerr=[low,high], color=color, marker=marker,
                        ls=style, capsize=3, label=group)
            ax.set(xscale='log', xticks=grid.K.unique(), xlabel='Retained features K', ylabel=metric+' (margin ratio)')
            ax.set_xticklabels([str(k) for k in grid.K.unique()])
            ax.grid(axis='y',alpha=.2)
    axes[0].axhline(.8,color='#777777',ls='--',lw=1,label='overall gate 0.8')
    axes[0].axhline(.7,color='#999999',ls=':',lw=1,label='class gate 0.7')
    axes[0].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlim(grid.K.min()/1.15, grid.K.max()*1.15)
        ax.legend(fontsize=8)
    fig.suptitle('Development n='+str(CONFIG['parameters']['dev_samples'])+' | sample bootstrap 95% CI; not confirmation')
    plt.show()
else:
    print('未开启 K 搜索，或候选干预/首个 K 验证尚未完成。')
path = search_folder / 'confirmation_protocol.json'
if path.exists():
    protocol = json.loads(path.read_text())
    print('独立确认标签计数:', protocol['label_counts'])
    print('排除正式前缀:', protocol['excluded_formal_prefix'], '| 源起始下标:', protocol['source_start_index'])
path = search_folder / 'selection_decision.json'
if path.exists():
    decision = json.loads(path.read_text())
    print('冻结 K:', decision['selected_k'], '| 确认失败策略:', decision['confirmation_failure_policy'])
    if decision['selected_k'] is None:
        print('没有 K 通过开发门槛；独立确认和正式 IG 均未执行。')''')
    md('''## 已完成的 Comp / Suff

Comp 越高越好，Suff 越低越好。所有方法调用同一个官方评价函数，保持原 Token 排名、扰动和“5 个非零比例概率差除以 6”的聚合。原始 ALTI 可独立完成；正式 SAE 方法仅在全部门槛通过后计算。未执行的结果不填值。''')
    code('''comparison = OUTPUT / 'all_comp_suff_comparisons.csv'
baseline = OUTPUT / 'original_alti_comp_suff.csv'
if comparison.exists():
    display(pd.read_csv(comparison))
elif baseline.exists():
    print('原始 ALTI 已完成；正式 SAE Comp/Suff 尚未执行。')
    display(pd.read_csv(baseline))
else:
    print('Comp/Suff 尚未完成。')
path = analysis / ('paired_contrasts_' + DATASET + '.csv')
if path.exists(): display(pd.read_csv(path))
path = OUTPUT / 'figures/comp_suff_comparison.png'
if path.exists(): display(Image(filename=str(path)))''')
    md('## 来源保护与保存位置')
    code('''path = OUTPUT / 'source_integrity_check.json'
if path.exists():
    integrity = json.loads(path.read_text())
    print('原 SAE / 结果保护:', 'PASS' if integrity['passed'] else 'FAIL')
    print('校验文件:', integrity['files'], '| SAE 训练:', integrity['sae_training_performed'])
print('源 Notebook:', CONFIG['notebook'])
print('结果目录:', OUTPUT)
print('新结果快照:', OUTPUT / 'notebook_snapshots' / (Path(CONFIG['notebook']).stem + '.executed.ipynb'))
print('共用代码:', PROJECT / 'scripts/sae_concept_workflow.py')''')
    if overrides:
        import ast
        tree = ast.parse(cells[1].source)
        lines = cells[1].source.splitlines(keepends=True)
        offsets = [0]
        for line in lines: offsets.append(offsets[-1]+len(line))
        edits = []
        missing = set(overrides)
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in overrides:
                    value = node.value
                    edits.append((offsets[value.lineno-1]+value.col_offset,
                                  offsets[value.end_lineno-1]+value.end_col_offset, repr(overrides[name])))
                    missing.discard(name)
        if missing:
            raise ValueError('Unknown Notebook configuration variables: ' + str(sorted(missing)))
        source = cells[1].source
        for start, end, replacement in sorted(edits, reverse=True):
            source = source[:start]+replacement+source[end:]
        cells[1].source = source
    nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {
        'display_name':'Python (feature-circuits uv)', 'language':'python', 'name':'feature-circuits-uv'},
        'language_info':{'name':'python','version':'3.10'}})
    nbf.validate(nb)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, target)
    print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output)
