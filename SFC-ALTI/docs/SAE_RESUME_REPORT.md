# SAE 续训交付报告
服务器079，实际工程 /root/autodl-tmp/SFC-ALTI；SFC、ALTI 原项目和 Python 环境未修改。

## PASS
- 真实 RTX 4090 D：原训练循环 7.494 -> 9.190 steps/s，短测 1.226 倍。
- 原 BERT-SST2、768×49152 SAE、batch 1024、100000-step scheduler 不变。
- 4 步预热、24 步 CUDA 同步计时；参数和 optimizer 更新逐位一致。
- Reconstruction loss、L0、VE 差异均 0；峰值显存均 2.218 GiB。
- 激活提取观测 7812 / 9413 tokens/s；BERT 计算未改，此差异含预热/测量波动。
- 两层 SAE 分别在第4步中断，重新启动 Python 恢复到12步：参数、optimizer、
  scheduler、RNG、Buffer、dead counters逐位一致；损失/质量日志除耗时外一致。
- 首次启动、完成跳过、required/off、身份冲突、损坏回退、双损坏停止通过。
- 两份 Notebook nbformat 和代码单元语法通过，单元格结构与原控制方式保留。
- 第0层旧 SAE 已校验哈希并引用到固定目录；权重未复制、未重新训练。

## 实测范围
短性能测试不包含验证和完整断点I/O，不能宣称全程有同样加速。
12层仅训练循环外推约44.48 ->36.27小时，不是完整实验实测。
同尺寸合成状态I/O：snapshot 0.949秒，安全保存3.370秒，单份1.31GB。
验证128样本耗时未重新测量。更新：按用户要求，完成且质量通过、best哈希有效后，自动删除该层latest/previous等完整训练状态，
保留best、指标、配置、日志与完成标记；未完成、质量不通过或best损坏的层不清理。
成功层不再累积两份1.31GB断点；通常只需当前训练层的两份完整断点加各完成层best。
层间将先前完成SAE权重暂存CPU，并gc回收训练器/optimizer闭包、释放CUDA缓存；
全部训练结束后恢复原后续归因所需设备接口。未改变任何训练超参数。
旧PID3841不能热更新此策略，旧文件未动。清理后完成层仍可推理/跳过，不能再恢复其终态optimizer。

## 完整断点与命名
固定目录 results/bert/bert_sst2/checkpoints/layer_XX_attention_output_ln/。
SST2训练侧与WikiText辅助语料身份完整记录；未改成三数据集混合训练。
保存latest.pt、previous.pt及SHA256、best.pt、identity.json、resume_status.json、
training_log.json、complete.json。临时写入、fsync、反序列化验证和原子替换。
损坏latest时显式告警并回退已验证previous；两份都坏停止，不当作首次训练。
保存模型、optimizer、scheduler、已完成step、全部配置、Python/NumPy/Torch
CPU/CUDA RNG、激活Buffer和索引/随机状态、数据位置、dead-feature状态、
trainer标量/张量状态、最佳权重、验证记录和累计耗时。
在原验证/保存机会：零基step0、500、1000…与最后一步提交完整状态。
原来只有best权重；新增完整状态写盘有额外开销，原验证/日志频率不变。
配置、模型/tokenizer、数据顺序、层位/hook不符时停止；不创建时间戳绕过冲突。
运行库/硬件/精度设置不一致也拒绝精确恢复。

## 优化
按同样randperm流重排索引，避免每步复制整个剩余Buffer；
有限缓存精确批次分词；dead_before仅在真正使用的resampling时点同步。
未改训练数学定义或任何超参数；未启用compile、BF16、FP16、TF32。
未默认启用inference_mode或跨批次激活缓存。

## 重要限制
PID3841仍为旧版后台进程，新逻辑不会热更新进它。
不要为切换新逻辑停止该进程：其未完成层仅有best权重，不能追溯恢复
optimizer/Buffer/RNG。新入口拦截与活跃旧worker竞争。
旧未完成权重不能伪装成可续训断点；新代码明确报错，避免从头偷偷重训。
未执行新版12层完整训练、完整Notebook训练执行或正式Comp/Suff评价。
跨进程续训测试是小型CPU BERT fixture；真实尺寸CUDA测试验证短更新等价，
尚未做完整规模CUDA跨进程恢复实验。

## 使用
Notebook：
notebooks/01_SFC_Guided_ALTI.ipynb
notebooks/02_BERT_SST2_Training.ipynb
主配置 RESUME = "auto"，Kernel重启后重新运行配置与初始化，再用原训练入口。
auto有断点恢复、无断点正常开始；required缺断点停止；off禁止覆盖已有层。

```bash
cd /root/autodl-tmp/SFC-ALTI
PY=/root/autodl-tmp/envs/feature-circuits/bin/python
# 原完整流程入口；首次和中断恢复使用同一命令
bash scripts/run_bert_sst2.sh full prepare --resume auto
bash scripts/run_bert_sst2.sh full validate --allow-training --resume auto
# 仅训练/恢复SAE，不启动后续归因与评价
"$PY" -B scripts/train_sae.py --config configs/bert_sst2_full_run.yaml --resume auto
# 查看全部SAE完成情况、最后保存步数及旧后台进程
"$PY" -B scripts/sae_status.py --experiment bert_sst2
```

## 文件与证据
新增 scripts/sae_state.py、sae_resume.py、sae_status.py、benchmark_sae_resume.py；
tests/resume_regression.py、resume_extended.py、checkpoint_io_profile.py。
修改 sfc_alti/pipeline.py、cli.py；scripts/bert_sst2_runner.py、
notebook_training.py、notebook_worker.py、notebook_progress.py；两份Notebook。
备份 logs/resume_upgrade_backup/。
历史 sfc_alti/train_sae.py保持字节不变，保护旧worker层间计算的SAE key。
新进程由pipeline初始化安装续训适配器。

实测原始证据：
logs/sae_speed_benchmark/report.json
logs/checkpoint_io_profile/report.json
logs/resume_regression/extended_report.json
results/bert/bert_sst2/completed_sae_migration.json

清理回归证据：logs/resume_regression/retention_report.json。保留原始续训测试报告；这些测试在清理策略加入前完成。

切换更新：用户选择新版训练后，旧PID3841已正常停止，旧权重/日志保留。第0层复用；旧第1层87193步因缺完整状态，显式从0重训。许可绑定模型/配置/旧权重哈希；验证报告logs/resume_regression/legacy_restart_report.json。新版prepare/session_000001已成功，固定目录results/bert/bert_sst2，验证准确率0.975(n=200)，ALTI重复分数最大误差0。尚未由Agent启动长训练。
