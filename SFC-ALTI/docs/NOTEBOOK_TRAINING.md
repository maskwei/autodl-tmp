# BERT-SST2 训练 Notebook

在 Jupyter 打开 /root/autodl-tmp/SFC-ALTI/notebooks/02_BERT_SST2_Training.ipynb，
选择 Python (feature-circuits uv) 内核。

1. 第一格选择 preset=pilot，将 allow_training 改为 True。GPU 未启用时保持 False 浏览配置。
2. 从上到下运行全部单元格，只创建面板与结果视图；不会自动启动训练。
3. 点击“1 准备模型 / ALTI”，等待任务 completed，查看分类准确率和 ALTI 检查日志。
4. 点击“2 训练并验证”。面板每 3 秒刷新阶段、优化器步数、当前层 ETA 与控制台日志。
   loss、验证 MSE、L0 和 Alive Features 曲线依据每 500 步写出的验证日志更新。
5. 随时重新执行下方训练、质量、特征、Token 和 Comp/Suff 单元格查看实际产物。
6. pilot 通过后，将 preset 改为 full，重新运行初始化与面板，再执行步骤 3–5。
   full 为 12 层、每层 100,000 步，最终样本请求数为 200；并非整个 SST2 评价集。
7. 验证集协议与参数固定后，将 confirm_final 改为 True，重新初始化，再点击“3 最终测试”。
   最终测试阶段不会训练缺失的 SAE，也不会使用最终测试数据调参。

修改 overrides 会生成新的配置身份。Notebook 与已有 CLI runner 使用同一配置哈希与模型版本固定机制，
已经完成的兼容 SAE 和阶段会自动复用。更改预算等训练参数可能需要重新训练对应 SAE。

后台进程与 Notebook 内核分离。关闭浏览器不会中断训练；重新打开并用相同 CONFIG 初始化即可重新连接。
重启 Notebook 内核也可以重新连接。服务器关机不会保留运行进程。
“停止当前任务”发送 SIGTERM，只作用于本 Notebook 当前工作进程组。
已完成的 SAE 层可复用；未完成的层会重新训练，尚不支持优化器状态续训。

主结果仍由原冻结 BERT 计算。SFC 节点筛选不等于完整跨模块电路；D2 的跨层传播是近似。
质量门槛失败时应改善 SAE，不应跳过门槛来生成正式结果。

进度文件：logs/notebook_training/<配置哈希>/jobs/<任务ID>/{progress.json,events.jsonl,console.log}
固定模型版本：logs/bert_sst2_runs/<配置哈希>/pinned_config.json
结果：面板下方 session.paths() 显示真实结果路径。
没有真实训练结果时显示待完成，不会自动加载 CPU 合成数据作为研究结果。
