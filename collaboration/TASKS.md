# SynapFlow Bio 任务分配及进度

| 阶段 | 任务 | 负责方 | 状态 |
|---|---|---|---|
| 协作评审 | 推送 `BIO-0001`、`BIO-0002` 与 `BIO-0003` 及 Bio 0.2.1 架构文档 | Gemini Neon | 🔄 进行中 |
| 核心实现 | 保留 Bio 0.1/0.2 底层 GPU 模块 + 实现五项 `0.2-C-Sem` 消融模块 | Gemini Neon | 🔄 进行中 |
| WebUI/测试 | 独立中文 WebUI（GPU 0 + GPU 1 睡眠 + 树突 L2 问答）与全量 pytest | Gemini Neon | ⏳ 待开发 |
| 底层实验 | Stage A (S/M GPU/CPU)、Stage B (`0.2-A`)、Stage C (`0.2-B`)、Stage F (GPU-1 睡眠) | Gemini Neon | ⏳ 待运行 |
| 语义实验 | Sem-1 词边界、Sem-2 概念聚类+反例、Sem-3 树突四组消融 (L1–L4)、Sem-4 2/3/4 因子、Sem-5 100 轮僵化 | Gemini Neon | ⏳ 待运行 |
| 暂缓项 | 百万字语料 (C4) 与百万神经元 (XL) 扩容（待 `BIO-0004` 双方复审） | — | ⏸ 暂缓 |
