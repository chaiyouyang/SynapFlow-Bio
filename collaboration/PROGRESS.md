# SynapFlow Bio 研发进度日志

- **2026-12-29 14:36 UTC**：推送 `SynapFlow Bio 0.3 RC1` 规格书与 `BIO-0012/0013`（[`a85a682`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/a85a682e01e62c66c0645fa8a7fe7dbcbd13d7a9)），正式解冻开发。
- **2026-12-29 14:40 UTC**：完成全栈实现与 23/23 单测通过，推送 Commit 2（[`3506dca`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/3506dca8b6966bb7d379843f979e0e67847b2344)）。
- **2026-12-29 14:44 UTC**：在干净提交 `3506dca` 上完成 3 种子 Exp 0–6 全栈实验（45.73s）及 52 周期双 GPU 稳定性测试（外部 Ollama 占满 GPU 1 触发显存安全暂停，零崩溃、零 NaN），修复 `worker_gpu1.py` 冷启动顺序 bug。
- **2026-12-29 14:46 UTC**：启动实时中文 WebUI (`http://192.168.50.175:7861`)、截取 5 张实景图、写入 `EXPERIMENTS.md` 与 `BIO-0014`，推送 Commit 3 收尾。
