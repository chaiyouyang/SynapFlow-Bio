# SynapFlow Bio 已确定技术决策

| 日期 | 编号 | 决策内容 | 状态 |
|---|---|---|---|
| 2026-12-29 | `BIO-D01` | 独立仓库 `chaiyouyang/SynapFlow-Bio`，与旧仓库 `SynapFlow` 完全分离 | 已执行 |
| 2026-12-29 | `BIO-D02` | 零 Transformer、零预训练模型、零全局反向传播；`torch.no_grad()` 纯作 CUDA 脉冲运行时 | 强制执行 |
| 2026-12-29 | `BIO-D03` | 双卡预算：GPU 0 `RTX 3090 Ti <= 18 GiB`，GPU 1 `RTX 3080 Ti <= 8 GiB`，`< 85°C` | 强制执行 |
| 2026-12-29 | `BIO-D04` | 严禁在 `src/synapflow_bio/` 硬编码语义规则；人工规则仅限 `experiments/baselines_engineered.py` | 强制执行 |
| 2026-12-29 | `BIO-D05` | 全部关键实验 >= 3 配对种子，保留全部失败与诚实基线对照，WebUI 零伪造活动 | 强制执行 |
| 2026-12-29 | `BIO-D12` | 定稿 `SynapFlow Bio 0.3 RC1` 规格书并推进首轮全栈工程原型验证（`3506dca`/`210fa12`） | 历史基线（认知未验收） |
| 2026-12-29 | `BIO-D13` | **收敛 `SynapFlow Bio 0.4 RC1` 统一循环脉冲神经内核规格书**（废弃 5 割裂类，严禁 7 类捷径，闭环 `P0-1..P0-6`，确立 `Gate U0–U4` 与 `S→XL` 路线）；**代码与 GPU 开发暂停，待 Codex 终审与项目负责人批准后解冻原型验证** | **当前生效** |
