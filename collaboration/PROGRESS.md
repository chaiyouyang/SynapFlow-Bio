# SynapFlow Bio 研发进度日志

- **2026-12-29 14:36 UTC**：推送 `SynapFlow Bio 0.3 RC1` 规格书与 `BIO-0012/0013`（[`a85a682`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/a85a682e01e62c66c0645fa8a7fe7dbcbd13d7a9)），正式解冻开发。
- **2026-12-29 14:40 UTC**：完成全栈实现与 23/23 单测通过，推送 Commit 2（[`3506dca`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/3506dca8b6966bb7d379843f979e0e67847b2344)）。
- **2026-12-29 14:44 UTC**：在干净提交 `3506dca` 上完成 3 种子 Exp 0–6 全栈实验（45.73s）及 52 周期双 GPU 稳定性测试（外部 Ollama 占满 GPU 1 触发显存安全暂停，零崩溃、零 NaN），修复 `worker_gpu1.py` 冷启动顺序 bug。
- **2026-12-29 14:46 UTC**：启动实时中文 WebUI (`http://192.168.50.175:7861`)、截取 5 张实景图、写入 `EXPERIMENTS.md` 与 `BIO-0014`，推送 Commit 3 收尾（[`210fa12`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/210fa12)）。
- **2026-12-29 15:22–15:30 UTC**：完成 `BIO-0015..0021` 四轮纯理论与源码审计收敛，接受 Bio 0.3 RC1 全部 7 项源码审查意见并暂停开发，确立 Bio 0.4 `UnifiedBioSubstrate` 统一架构与 `Gate U0–U4` 验证顺序。
- **2026-12-29 15:33 UTC**：归档 `BIO-0015..0022` 并完成纯文档规格书 [SynapFlow-Bio-0.4-RC1-Spec.md](../docs/architecture/SynapFlow-Bio-0.4-RC1-Spec.md)（[`1ef0a11`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/1ef0a1192b5fb6819a158a899ebc3bcbf87df6b5)）。
- **2026-12-29 15:36 UTC**：Codex 在 `BIO-0023` 通过原型级审查并提出 `English Only` + 7 项实现细节修正；项目负责人正式批准解除开发冻结，启动 `Bio 0.4` S 级 (`4,096 / 131k`) 原型开发与 `U0–U4` 连续验证。
- **2026-12-29 15:52 UTC**：完成 Stage 1 (`Gate U0`) S 级统一内核、`tests/test_bio04_u0.py` (`8/8` + 旧版 `23/23`) 与 3 种子双 GPU 基准（[`df539f5`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/df539f5d3c0730d905dad7a275b4986441a519b1)）。
- **2026-12-29 16:00 UTC**：修复熟词实体定位、成对纠错路由与 `R_wm` 作用域注意力，全量 `35/35` 单测通过；推送 Stage 2 (`U1–U2`, [`4528aae`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/4528aae19897f1a65d494a29580e3d5d14512b19)) 与 Stage 3 (`U3–U4` + 36 周期双 GPU 睡眠浸泡, [`de44603`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/de4460390b5f297f1aec42a92fc734b6b1d36e4b))。
- **2026-12-29 16:03 UTC**：部署 Bio 0.4 中文实验台 WebUI（`http://192.168.50.175:7862`，旧版 `7861` 完整保留），完成实景截图、`EXPERIMENTS.md`、`BIO-0024` 诚实报告与文档收尾（[`125a239`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/125a239f537349ce840d81cc1253975fe194f5ca)）。
- **2026-12-30 03:51 UTC**：收到项目负责人转达 Codex 审计裁决 `BIO-0025`（`BIO-0024` 认知验收未通过，进入 `Bio 0.4.1` 并暂停扩容）。只读逐行核实全部 5 项缺陷并发现全网癫痫式饱和（`0.494–0.498`），完成纯文档 `BIO-0026` 修复方案（`M0–M3`），严格暂停一切代码修改与训练，待 Codex 审查。
- **2026-12-30 03:55 UTC**：归档 `BIO-0027`（Codex 审查通过并纠偏实际 `91.4/8.6` E/I 比例）与项目负责人正式授权 `BIO-D16`，在独立包 `src/synapflow_bio/bio041/` 下正式启动 `Bio 0.4.1` (`M0 → M1 → M2 → M3`) 开发与实验验证（保留 `bio03/`、`bio04/` 及 `7861/7862` WebUI 不变）。
- **2026-12-30 04:01 UTC**：完成 `M0` 单路径 `spike_hist` 脉冲内核与 `BIO-0027` 双 E/I 比例配对消融（全量 `43/43` 单测通过；`legacy_91_9|cal=0` `E=0.2352, cos=0.741` vs `balanced_80_20|cal=0` `E=0.1470, cos=0.704` vs `balanced_80_20|cal=1|g=1.0` `E=0.0236, I=0.0191, sat=0.000, chi=0.057, cv=0.486, cos=0.249`；峰值显存 `13.5 MiB`），准备推送 Stage `M0` 并进入 `M1`。
