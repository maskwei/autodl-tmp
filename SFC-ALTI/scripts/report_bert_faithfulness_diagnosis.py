#!/usr/bin/env python3
"""Render the requested Markdown diagnosis from completed, independent artifacts."""

def _bert_paths():
    """Load the shared relocation helper without requiring a package install."""
    import importlib
    import sys
    from pathlib import Path
    project = next(p for p in Path(__file__).resolve().parents if (p / 'sfc_alti').is_dir())
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    return importlib.import_module('sfc_alti.result_paths')

import csv
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results/bert/bert_sst2"
OUT=RUN/"faithfulness_diagnosis/figure3_42267c56667ab3d7_dev16_v1"


def read_csv(name):
    with (OUT/name).open() as stream:return list(csv.DictReader(stream))


def read_json(name):return _bert_paths().loads_result_json((OUT/name).read_text())


def table(rows,columns):
    def value(x):
        if x is None or x=="":return "—"
        if isinstance(x,(dict,list)):return str(x).replace("|","/")
        try:
            number=float(x)
            if abs(number)>0 and abs(number)<1e-4:return f"{number:.3e}"
            return f"{number:.6f}" if number!=int(number) else str(int(number))
        except (TypeError,ValueError):return str(x).replace("|","/")
    return "\n".join(["| "+" | ".join(title for key,title in columns)+" |",
        "|"+"|".join("---" for _ in columns)+"|",*[
            "| "+" | ".join(value(r.get(key)) for key,title in columns)+" |" for r in rows]])


def main():
    import sys
    sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
    from bert_figure3_validation import digest
    assert read_json("gpu_complete.json")["complete"]
    assert (OUT/"stage3_reference_rebuild_checks.json").exists()
    original=read_csv("stage1_all_existing_values.csv")
    original_full=[r for r in original if r["experiment"]=="42267c56667ab3d7"]
    selected=[r for r in original_full if r["method"]=="selected" and r["group"]=="overall" and r["error_mode"]!="remove"]
    representative=[r for r in original_full if r["method"]=="selected" and r["top_k_per_layer"]=="32" and r["start_layer"]=="4" and r["error_mode"] in ["default","keep"]]
    stage2=read_csv("stage2_recovery.csv")
    activations=read_csv("stage3_per_sample_layer_activations.csv")
    mapping=read_json("stage3_mapping_checks.json")
    rebuilt=read_json("stage3_reference_rebuild_checks.json")
    isolation=read_csv("stage3_single_layer_isolation.csv")
    sensitivity=read_csv("stage3_reference_sensitivity.csv")
    scan=read_csv("stage4_development_scan.csv")
    rankings=read_json("stage4_rankings_and_controls.json")
    identity=read_json("development_identity.json")
    protected=read_json("protected_before.json")
    changed=[p for p,h in protected.items() if digest(Path(p))!=h]
    assert not changed
    original_audit=read_json("stage1_audit.json")
    n=len(identity["samples"])
    per_layer=[]
    for l in range(12):
        rows=[r for r in activations if int(r["layer"])==l]
        per_layer.append(dict(layer=l,selected=32,
            active_anywhere=statistics.mean(float(r["selected_features_active_anywhere"]) for r in rows),
            total_l0=statistics.mean(float(r["mean_total_l0"]) for r in rows),
            selected_l0=statistics.mean(float(r["mean_selected_l0"]) for r in rows),
            active_coverage_percent=100*statistics.mean(float(r["selected_active_coordinate_coverage"]) for r in rows)))
    counts=mapping["reference_counts"]
    lengths={r["sample_id"]:int(r["tokens"]) for r in activations}
    fallback_used=sum(counts[p]==0 for length in lengths.values() for p in range(1,length-1))
    content_tokens=sum(length-2 for length in lengths.values())
    data_columns=[("top_k_per_layer","K/层"),("start_layer","起始层"),("error_mode","Error"),("group","原预测组"),("n","n"),
        ("fm","m(M)"),("fc","m(C)"),("fempty","m(∅)"),("fccomp","m(M\\C)"),
        ("faithfulness","F"),("completeness","Comp"),("denominator","分母"),
        ("faithfulness_plus_completeness_minus_one","F+Comp−1")]
    selected_overall_table=table(selected,data_columns)
    class_table=table(representative,data_columns)
    restore_table=table([r for r in stage2 if r["group"]=="overall"],[("start_layer","起始层"),("state","状态"),
        ("mean_margin","平均 Margin"),("max_logit_error","最大 Logit 误差"),("changed_predictions","分类变化 /16"),
        ("positive_prediction_fraction","正面输出比例"),("normalized_recovery","恢复分数")])
    occupancy_table=table(per_layer,[("layer","层"),("selected","所选特征"),("active_anywhere","每文本至少激活一次"),
        ("total_l0","每 Token 全部活跃数"),("selected_l0","每 Token 所选活跃数"),("active_coverage_percent","活跃坐标覆盖 %")])
    isolation_table=table([r for r in isolation if r["group"]=="overall"],[("condition","仅干预该层"),("fm","m(M)"),
        ("fc","m(C)"),("fempty","m(∅)"),("faithfulness","F"),("completeness","Comp"),("C_positive_fraction","正面输出比例")])
    sensitivity_table=table([r for r in sensitivity if r["group"]=="overall"],[("condition","参考策略"),("start_layer","起始层"),
        ("fm","m(M)"),("fc","m(C)"),("fempty","m(∅)"),("faithfulness","F"),("completeness","Comp"),("C_positive_fraction","正面输出比例")])
    scan_table=table([r for r in scan if r["method"]=="selected" and r["group"]=="overall"],[("k","K/层"),("start_layer","起始层"),
        ("error_mode","Error"),("feature_nodes","特征节点"),("error_nodes","误差节点"),("faithfulness","F"),("completeness","Comp")])
    control_table=table([r for r in scan if r["group"]=="overall" and r["start_layer"]=="4" and r["error_mode"]=="default"],
        [("k","K/层"),("method","方法"),("feature_nodes","特征节点"),("faithfulness","F"),("completeness","Comp")])
    full_error=max(float(r["max_logit_error"]) for r in stage2 if r["state"]=="B_all_features_and_errors")
    artifact_table=table([dict(file=p.name,description=description) for p,description in [
        (OUT/"stage1_all_existing_values.csv","全部 165 行历史数值、分类分层、分母、F+Comp−1、输出塌缩统计"),
        (OUT/"stage1_audit.json","历史逐批记录、样本顺序、固定类别、基线及源码一致性"),
        (OUT/"stage2_recovery.csv","A/B/C/D、空电路；包括正负预测组"),
        (OUT/"stage2_per_example_logits.json","每条开发文本的固定目标及全部状态 logits"),
        (OUT/"stage3_per_sample_layer_activations.csv","16×12 条逐文本逐层激活、CLS/SEP 与覆盖率"),
        (OUT/"stage3_mapping_checks.json","Hook、原生代数、Padding、Complement、批次一致性"),
        (OUT/"stage3_reference_rebuild_checks.json","原参考复算及批次分组验证"),
        (OUT/"stage3_reference_sensitivity.csv","开发分布参考的敏感性结果及类别分层"),
        (OUT/"stage3_single_layer_isolation.csv","单层干预结果及类别分层"),
        (OUT/"stage4_rankings_and_controls.json","复用的排序、控制集合、可行性与 K32 逐层重现检查"),
        (OUT/"stage4_development_scan.csv","36 种开发集条件、108 行分类分层结果"),
        (OUT/"development_identity.json","开发数据来源、独立性、模型和参考身份"),
        (OUT/"protected_before.json","2426 个既有文件的执行前 SHA256"),
        (OUT/"preservation_audit.json","第一阶段历史文件保护检查"),
        (OUT/"preservation_gpu.json","小规模 GPU 诊断保护检查及用时"),
        (OUT/"preservation_followup.json","参考与单层诊断后的保护检查")]],[("file","文件"),("description","内容")])
    text=f"""# SFC_FAITHFULNESS_DIAGNOSIS

日期：2026-10-22。服务器：AutoDL 079。项目：`{ROOT}`。
状态：已完成既有结果审计、16 条开发文本的 A/B/C/D 恢复检查、节点映射与参考核查、已有排序 K=32/64/128 扫描；另完成小规模参考敏感性与单层隔离。

## 结论

**当前低 Faithfulness 的直接表现已经定位：保留选中集合后，输出几乎塌缩为负面类别；正负原预测组的 Margin 在汇总时相抵。新的干预对照支持上游/中间层的信息保留不足，未发现 Hook、特征 ID、Complement、参考缓存或全节点恢复错误。SAE Error 不是本次小样本中的主要限制。**

最有区分力的证据是：上游正常时，只限制第 11 层到相同的 32 个特征，F=0.975565；同时限制第 4–11 层，F=0.031055。这个条件对照说明，末层特征本身可以读出大部分分类信息，但此前多层的稀疏保留破坏了供其使用的上游信息。它没有确定唯一缺失的节点或完整跨层边电路。

不能把改变起始层到 11 当作原实验的修复或公平改进：它把更多计算免费交给完整 BERT，解释范围发生变化。

## 0. 固定条件、范围与数据独立性

- BERT：`{identity['model']['checkpoint']}`，revision `{identity['model']['resolved_revision']}`；FP32、eval、冻结权重。权重 SHA256：`{identity['model']['weights_sha256']}`。
- 同一组 12 个已训练 SAE，字典维度 49,152；Hook 均为 `bert.encoder.layer.<L>.attention.output.LayerNorm`。逐个验证既有 checkpoint 内容哈希和模型指纹。
- 历史主实验：`{RUN}/figure3_validation/42267c56667ab3d7`，1000 条官方 SST2 test，已完成；仅读取已有产物，不做新的 test 推理或阈值选择。
- 新诊断：既有 SST2 train 侧独立验证分区中未用于原 128 条参考均值的前 {n} 条合格文本；与参考、候选发现、因果筛选、独立最终 test 均无文本重叠。具体 ID/哈希在 `development_identity.json`；不使用标签选样、评分或调参。原 BERT 预测恰为负面 8 条、正面 8 条。
- 没有重新训练 SAE，没有重新计算发现/因果重要性分数，没有改变已选集合，没有改写旧 Figure 3、D1、D2、ALTI 结果。
- 复用现有 `BertBridge`、`roles_for`、`make_reference`、`aggregate`、模型/SAE loader、`capture`、`output_hook`、`margin`，以及实际 SFC `run_with_ablations` 和官方归一化语句。诊断仅把 metric 的返回值从 Margin 换成 logits，以比较误差；原实验文件没有修改。
- 本诊断为有限样本的确定性排错，没有新做总体效果的置信区间或多种子结论。

## 1. 原始评价数值与一致性

审计了主实验 162 行和此前 128 条快速实验的 3 行，共 **165 行**。从原逐批记录重算各组均值和官方比值，与保存汇总的最大数值差为 **0**。主实验 36 个实际计算条件的 ID、顺序、原预测目标类别、m(M)、m(∅) 均与对应 baseline 一致；没有重复样本。三个声明 Error Mode 中 `remove` 是 `default` 的精确别名，故不是 54 个独立计算条件。

全部方法、K、起始层、Error Mode、正负原预测组的完整数值见 `stage1_all_existing_values.csv`。以下先列选中集合总体结果：

{selected_overall_table}

K=32、起始层 4 的类别分层：

{class_table}

### 汇总接近零的直接算术原因

默认 Error 设置、K=32、Layers 4–11：

- 原预测负面 475 条，F=0.473484；原预测正面 525 条，F=−0.515160；总体 F=−0.021958。
- 保留 C 后，**999/1000 条预测为负面**，正面输出比例仅 0.001；`logit(positive)-logit(negative)` 均值为 −2.004464、标准差为 0.355913。并非两个类别都具有相同的“约零恢复”。
- 分母 m(M)−m(∅)=5.908793，类别分母分别为 6.205688、5.640174；没有近零分母放大或归一化失稳。
- 空电路始终输出正面，原预测组的固定目标将其变成负组约 −0.916663、正组约 +0.916663。主实验整体 m(∅)=0.045833 来自 475/525 的组别比例；平衡的开发样本整体 m(∅) 约为 0，也符合相同计算规则。
- 两个起始层的空电路相同符合 BERT 结构：它们都将第 11 层的 CLS 表示设为固定参考，之后的逐 Token FFN 和分类头不能再引入文本信息。

`F + Comp − 1` 已逐行输出，例如默认 K32/start4 为 −0.858326。**这个数不要求等于零**：非线性网络和多层联合干预不满足可加分解，不能把非零值当成实现错误，也不能直接将它解释为已验证的某种特征交互机制。

### 四状态一致性核对

模型/SAE 指纹、参考 ID 和原代码哈希来自同一历史 identity；当前源文件与历史记录一致。各条件使用相同评价 ID、相同顺序、固定原预测类别和对应起始层的同一完整字典节点范围。C 与补集使用同一参考，Error 与 Feature 位均一起反转；m(∅) 在该范围内均消融。

原 `feature_sets['all']` 是每层 256 个候选，不是全部 49,152 个字典坐标。此次恢复上限 B/C 使用真正的全字典布尔掩码，避免将候选全集误称为全节点。

## 2. 全节点恢复与 SAE Error 上限

A 为原模型；B 保留全部特征和误差；C 保留全部特征、误差使用原固定参考均值；D 使用既有 32 个选中特征。所有 Margin 的目标类别均固定为 A 的原预测。

{restore_table}

完整正负组和每条文本的 logits 分别见 `stage2_recovery.csv`、`stage2_per_example_logits.json`。

**B 的最大 logit 误差为 {full_error:.3e}，没有分类变化。** 因此在本次测试覆盖范围内，全节点重构、Hook 位置和多层干预没有破坏原模型。

C 在两个层范围内的恢复分数分别约 1.044050、1.039392，同样没有分类变化。误差均值替换有可测的 logit 影响（最大约 0.34），但没有导致行为恢复崩溃。大于 1 仅表示这个 Margin 指标略超过原模型，不表示准确率超过 100%。D 中保留 Error 也仅将 F 从约 0.031 提到约 0.041–0.043。因此 **SAE Error 不是此次低 F 的主要瓶颈**；这不是对全部输入和所有可能干预的无限范围保证。

## 3. 节点、位置、Mask 和参考均值诊断

### 节点映射及实际激活

Feature ID 是每层字典的全局列索引，形成长度为 49,152 的一维布尔掩码，并作用在该层每一个非 PAD Token，包括 CLS/SEP。它不是逐 Token 单独选择的电路节点；这个聚合粒度与论文模板任务中保留位置的节点定义有差别。

对 16 条开发文本逐条逐层记录激活，共 192 行：

{occupancy_table}

所选特征并非全部不触发：平均每条文本至少激活一次的选中特征约 25.75–32 个。但每个 Token 全部活跃坐标约 6,846–9,763 个，选中坐标平均只占其约 0.094%–0.158%。这支持大量表示分量被置为均值的判断；**活跃数量覆盖率不等于重要性、能量或因果贡献覆盖率，不能单独证明必须扩大到某个 K**。

两条文本的独立代数核对复用现有原生 `output_hook`：按实际 masks 构造 `decode(where(mask,z,zmean)) + where(error_mask,error,error_mean)`。它与官方消融经过原桥接层的最终 logits 最大差为 **{mapping['upstream_vs_existing_native_hook_max_logit_error']}**。12 个 Hook 的触发顺序、ID 均正确；保留/替换潜在坐标误差均为 0，每层所有有效位置均有实际干预。

### Attention Mask、CLS、SEP、Padding、Complement

- PAD 在 setter 中原样保留；PAD 不进入参考均值统计。原生代数核对中的 PAD 逐值相同。
- CLS 参考单独存于 role=0，SEP 存于 role=199；内容按原绝对 Token 位置取值，不把不同长度的 SEP 混入正文位置。
- Complement flag 与显式反转全部 Feature/Error 掩码的 logits 最大差为 **{mapping['complement_flag_vs_explicit_masks_max_logit_error']}**。
- A、D、补集、空电路的单条/成批比较最大 logit 差不超过 1.2e−6；倒序成批的输出误差为 0，分类一致。这些是对实际 logits 的检验，没有只检查掩码是否互补。
- 未观察到的内容位置回退为 pooled content mean。开发文本中，{content_tokens} 个正文 Token 有 {fallback_used} 个使用该回退。该规则是显式的变长文本适配，不是论文模板位置对齐的逐项复现。

### 参考缓存与批次分组

原参考来自独立训练侧 128 条文本，不按类别条件化，不使用最终 test 激活。用相同代码和同一批原始参考文本，重建第 0、11 层均值：特征均值、误差均值及计数均与缓存逐值一致（最大误差 0）。把 8 条参考文本改为 batch=2/4 累加，最大差为特征 4.292e−6、误差 7.629e−6，处于 FP32 运算差异范围；没有样本计数或位置分组改变。

### Mean Ablation 与官方定义的差异及敏感性

官方 Figure 3 对模板化对比样本进行按位置 Mean Ablation，代码对 patch 分布沿样本维求均值。当前实现冻结独立训练侧参考均值，对自然语言变长句子使用 CLS/SEP 特殊角色和绝对位置正文均值。数据分布、位置对齐、节点聚合粒度均有明确适配；不能把当前代码称为原论文全部设置的逐项复现。

另有一个**选择与评价目标的差异**：已有候选/因果验证使用 `{rebuilt['feature_selection_ablation_reference']}` 单节点消融并保留 clean SAE error；Figure 3 评价是多层联合、均值替换未选节点。这不是掩码代码错误，但单节点重要性排序没有优化联合保留的充分性。

为判断固定参考分布的影响，仅在同一 16 条开发文本上构建不使用标签的开发分布参考，保持角色规则、模型和 K32 不变；没有改写原缓存、没有使用最终 test 均值、没有选择新策略：

{sensitivity_table}

参考分布变化将 F 从约 0.031–0.043 改为约 0.116–0.158，说明 Mean Ablation 参考具有实质影响。但仍远低于 1，且 14/16 条输出为负面，所以当前证据不支持“只需换均值就能恢复电路”。这个敏感性条件仍保留 BERT 变长角色适配，**不声称它是严格的原论文对比样本实验**。

### 单层隔离：为何多层集合不能直接解释为“关键特征没用”

只干预指定一层，其他层原样运行；各行 m(∅) 按自己的干预范围重算，因此比较时同时列出原始 Margin：

{isolation_table}

相同的末层 32 个特征在上游完整时恢复约 97.6% 的归一化 Margin；第 4、8 层的稀疏保留则不足以支持后续完整计算。多层同时保留当前特征时，即使末层 ID 正确，供末层使用的输入也已改变。**这一条件对照支持“现有早中层集合未保留充分的上游信息”，不支持把末层筛选整体判为无效。** 没有通过改变起始层去替换既有正式结果。

## 4. 只用已有排序的开发集规模扫描

现有 `feature_effects.csv` 有 12×256=3072 个因果验证条目，并非 12×49152 的完整字典因果排序。对保存的 `abs(mean_effect)` 排序复用实际 `validate_candidates` 中的筛选、随机、激活匹配代码块；未运行特征发现或新单节点消融。K32 的 selected/random/activation_matched 在全部 12 层均逐 ID 重现历史集合；K64/128 的 selected 是该排序的嵌套前缀。

固定、预声明的 K={list(rankings['sets'])} 在 16 条开发文本上扫描两个层范围、两个独立 Error 设置和三个方法，共 36 条件、108 行分类分层结果。不根据最终 test 选择阈值，也没有把诊断结果写回正式配置。

选中集合：

{scan_table}

Layers 4–11、默认 Error 的等数量对照示例；全部其余设置在 `stage4_development_scan.csv`：

{control_table}

K128 的默认 F 约为 0.0403/0.0401；保留 Error 为约 0.0490/0.0487。扩大四倍没有解决充分性不足。K64 也没有单调改善。因此不能断言“32 太小，任意扩大即可修好”，也不能从这 16 条文本确定最小充分 K。

控制集合限制必须披露：K128 时，256 个活跃候选排除选中 128 个后只剩 128 个；随机与激活匹配对照因而成为同一个剩余集合，只是排列可能不同。此时两者是同一对照，不能作为独立重复证据。没有伪造超过已有因果排序范围的候选，也没有为了制造更大的扫描重新训练 SAE。

## 5. 七项明确回答

1. **直接原因是否已定位？** 数值层面已定位：C 输出塌缩且两类固定目标的 Margin 抵消；干预层面已定位到早中层稀疏保留不足的条件证据（末层单独保留有效，多层联合无效）。尚未定位唯一缺失的节点、边或最小充分集合；参考分布也有实质影响，不能声称存在一个已完全解释的单一根因。
2. **是否存在代码错误？** 本次覆盖的全节点恢复、Hook、ID、有效位置、误差位、Complement、参考缓存、批次与原始比值均未发现错误。已发现的是需要披露的实验语义差异、汇总掩盖类别塌缩，以及 K128 控制集合退化；它们不等价于数值实现损坏。有限样本检查不能保证所有未经测试的输入组合。
3. **SAE Error 是否限制 Faithfulness？** 在本次开发诊断中不是主要瓶颈：保留全部特征而均值替换 Error 的恢复分数约 1.04，分类不变；选中特征保留 Error 也不能恢复充分性。不据此宣称 Error 在所有任务中无影响。
4. **当前节点是否过少？** 当前多层集合不充分，早中层的输入信息保留不足；其活跃坐标覆盖很小。但末层 32 个特征在完整上游条件下已高度有效，K128 的整体恢复仍低，故“数量过少”不是已被单独证实的充分解释。现有排序只覆盖每层 256 个候选。
5. **是否主要表现为必要性而非充分性？** 是，在当前干预定义下表现为较强的联合移除敏感性、较弱的多层联合保留恢复。这里是条件性必要性证据，不能升级为对全部文本的逻辑必要性、完整跨层电路或 ALTI Token 排名有效性的证明。
6. **不重训 SAE 的最小修复是什么？** 未发现需修改的 Hook/恢复错误，因此不应做会无依据改变分数的代码补丁。保持语义的最小改进是强制输出类别分层、输出类别比例、A/B/C/D 恢复与掩码/参考检查，防止再用总体 F 掩盖塌缩。要改善算法，下一步应另立开发集实验，先对齐筛选与评价的干预目标，再检验保留必要上游支持是否有效；当前没有证据可承诺某个 K、均值或类别策略必然修复。
7. **修复会否改变语义、需要什么回归？** 见下表。此次只实施独立诊断与报告，没有实施新的选择算法、类别条件化参考或更换正式评价范围。

| 后续动作 | 是否改变实验语义 | 必要回归与公平性条件 | 本次状态 |
|---|---|---|---|
| 增加类别分层、输出塌缩指标、原始 Margin 和恢复检查 | 否，若仅增加输出 | 固定 ID/目标/模型；重算值与既有 165 行一致；A≈B | 独立诊断中已完成；未改旧流水线 |
| 修改参考来源、角色/位置均值或 pooled 回退规则 | 是，改变干预与基线 | 每种策略重算相同范围的四个状态；统一所有方法；先开发集；不混用 m(∅) | 仅做开发分布参考敏感性；未替换原参考 |
| 将零消融筛选改为与均值联合保留匹配的筛选/验证 | 是，改变选择目标 | 独立发现/因果/开发分区；不读取最终 test 选特征；同规模对照；联合干预检查 | 仅提出，未实施 |
| 按类别筛选、改为类别条件输出目标或构造对比样本 | 是，改变任务/目标/样本分布 | 固定标签映射与目标定义；正负分别验证；无泄漏；原结果保留为独立基线 | 仅提出，未实施 |
| 保留更多上游特征，或把解释范围改为仅最后一层 | 是，改变规模或免费计算范围 | 同一层范围/节点预算下比较；重算自己的空电路；不能与原多层分数混称同一任务 | 单层隔离仅用于诊断，未修改正式范围 |
| 扩大 K/阈值或候选范围 | 是，改变节点集合/预算 | 只能用有来源的已有排序；匹配控制数；报告 K128 对照同一集合；不得用最终 test 调参 | 仅开发集 K32/64/128；未选新 K |

## 6. 结果保护、可复核文件与执行方式

执行前后检查 **{len(protected)} 个既有文件 SHA256**，改变文件数为 **{len(changed)}**。原 BERT/SAE 内容由 loader 额外验证。GPU 主诊断耗时约 {read_json('preservation_gpu.json')['elapsed_seconds']:.1f} 秒，参考/单层小规模跟进约 {rebuilt['elapsed_seconds']:.1f} 秒；均已结束，没有后台训练或正式大规模重跑。

产物目录：`{OUT}`。

{artifact_table}

独立诊断脚本（均不修改现有桥接/评价模块）：

```bash
cd /root/autodl-tmp/SFC-ALTI
PY=/root/autodl-tmp/envs/feature-circuits/bin/python
$PY -u scripts/diagnose_bert_faithfulness.py --phase audit
$PY -u scripts/diagnose_bert_faithfulness.py --phase gpu --samples 16 --batch-size 4
$PY -u scripts/diagnose_bert_reference_and_layers.py
$PY scripts/report_bert_faithfulness_diagnosis.py
```

以上命令是可复核入口，不代表仍有任务待执行。新增诊断文件可重算；原 Figure 3 与 ALTI 方法产物保持独立。

## 7. 依据与解释边界

- [SFC 论文 §3.2 与 Figure 3](https://arxiv.org/html/2403.19647v3#S3.SS2)：按位置 Mean Ablation、留出评价、F 理想为 1、补电路分数理想为 0；不是 Token 删除的 Comp/Suff。
- [固定版本官方消融](https://github.com/saprmarks/feature-circuits/blob/7fbd82b895ae16294f4e6fc7bfc675d1d680d659/ablation.py) 与 [官方 Figure 3 Notebook](https://github.com/saprmarks/feature-circuits/blob/7fbd82b895ae16294f4e6fc7bfc675d1d680d659/experiments/faithfulness.ipynb)：本项目实际调用函数/公式，实际工作文件哈希另有记录。
- 当前没有测量完整跨层边电路，不能把集合消融诊断当作边验证。尚未测试类别分离筛选、对比样本、语义位置聚合或新增上游支持节点；这些保留为后续独立方案。
- 不宣称本次小样本诊断已经找到普适最小电路、不宣称更换均值必然有效，也不由此推导 D1/D2 或最终 Token 归因的优劣。
"""
    path=OUT/"SFC_FAITHFULNESS_DIAGNOSIS.md"
    path.write_text(text,encoding="utf-8")
    print(str(path))
    print("report_bytes",path.stat().st_size,"historical_rows",len(original),"dev_scan_rows",len(scan),"protected",len(protected))


if __name__=="__main__":main()
