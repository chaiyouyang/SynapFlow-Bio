# SynapFlow Bio 任务分配及进度

| 阶段 | 任务 | 负责方 | 状态 |
|---|---|---|---|
| 规格书 | `Bio 0.3 RC1` 规格书 + `BIO-0012` / `BIO-0013` | Gemini Neon | ✅ 已推送 (`a85a682`) |
| 核心实现 | `bio03/` 四原语 GPU 内核、MiniGrid 纠缠感知、语言/语义消融、WebUI、23 项单测 | Gemini Neon | ✅ 已推送 (`3506dca`) |
| 基准实测 | Exp 0–6（3 种子）+ 52 周期双 GPU 稳定性测试（护栏实战触发） | Gemini Neon | ✅ 完成 |
| 交付归档 | 5 张 WebUI 实景图、`EXPERIMENTS.md`、`BIO-0014`、`README.md` | Gemini Neon | ✅ 完成 |
| 下一轮 (0.3.1) | 双稳态工作记忆、正交轮廓编码、`op_sim` 拒答下界、影子交接复测 100 轮 | — | ⏹ 已并入 Bio 0.4 统一架构 |
| 理论收敛 (0.4) | 归档 `BIO-0015..0022`，发布 `SynapFlow Bio 0.4 RC1` 规格书（闭环 `P0-1..P0-6`） | Gemini Neon | ✅ 已完成（纯文档） |
| Bio 0.4 原型 | 统一 `UnifiedBioSubstrate`、`S` 级 (`4k/131k`) 与 `Gate U0–U4` 实测 | 待负责人批准 | ⏸ 暂停开发，等待批准 |
