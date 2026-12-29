# SynapFlow Bio 研发进度日志

- **2026-12-29 14:36 UTC**：推送 `SynapFlow Bio 0.3 RC1` 规格书与 `BIO-0012/0013`（[`a85a682`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/a85a682e01e62c66c0645fa8a7fe7dbcbd13d7a9)），正式解冻开发。
- **2026-12-29 14:40 UTC**：完成全栈实现与 23/23 单测通过，推送 Commit 2（[`3506dca`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/3506dca8b6966bb7d379843f979e0e67847b2344)）。
- **2026-12-29 14:44 UTC**：在干净提交 `3506dca` 上完成 3 种子 Exp 0–6 全栈实验（45.73s）及 52 周期双 GPU 稳定性测试（外部 Ollama 占满 GPU 1 触发显存安全暂停，零崩溃、零 NaN），修复 `worker_gpu1.py` 冷启动顺序 bug。
- **2026-12-29 14:46 UTC**：启动实时中文 WebUI (`http://192.168.50.175:7861`)、截取 5 张实景图、写入 `EXPERIMENTS.md` 与 `BIO-0014`，推送 Commit 3 收尾（[`210fa12`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/210fa12)）。
- **2026-12-29 15:22–15:30 UTC**：完成 `BIO-0015..0021` 四轮纯理论与源码审计收敛，接受 Bio 0.3 RC1 全部 7 项源码审查意见并暂停开发，确立 Bio 0.4 `UnifiedBioSubstrate` 统一架构与 `Gate U0–U4` 验证顺序。
- **2026-12-29 15:33 UTC**：归档 `BIO-0015..0022` 并完成纯文档规格书 [SynapFlow-Bio-0.4-RC1-Spec.md](../docs/architecture/SynapFlow-Bio-0.4-RC1-Spec.md)（[`1ef0a11`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/1ef0a1192b5fb6819a158a899ebc3bcbf87df6b5)）。
- **2026-12-29 15:36 UTC**：Codex 在 `BIO-0023` 通过原型级审查并提出 `English Only` + 7 项实现细节修正；项目负责人正式批准解除开发冻结，启动 `Bio 0.4` S 级 (`4,096 / 131k`) 原型开发与 `U0–U4` 连续验证。
- **2026-12-29 15:52 UTC**：完成 Stage 1 (`Gate U0`) S 级统一内核、`tests/test_bio04_u0.py` (`8/8` + 旧版 `23/23`) 与 3 种子双 GPU 基准（`results/bio_0.4/u0_results.json`：`1.151 ms/tick`、`235.3 MiB` VRAM、`0.2-B` 8/16 字间隔 `100%`、中心化抗噪 `0` vs 重复场景 `58`、`P0-5` `100×` 重复假双源 `0`、Bio 0.3 100 轮真实 `theta=[0.55,1.68]` + `R0=0.25` + `collateral=12.5%` 三因归因与 Bio 0.4 `R0/R100=1.00/1.00`）。
