# SynapFlow Bio 任务分配及进度

| 阶段 | 任务 | 负责方 | 状态 |
|---|---|---|---|
| 规格书 | `Bio 0.3 RC1` 规格书 + `BIO-0012` / `BIO-0013` | Gemini Neon | ✅ 已推送 (`a85a682`) |
| 核心实现 | `bio03/` 四原语 GPU 内核、MiniGrid 纠缠感知、语言/语义消融、WebUI、23 项单测 | Gemini Neon | ✅ 已推送 (`3506dca`) |
| 基准实测 | Exp 0–6（3 种子）+ 52 周期双 GPU 稳定性测试（护栏实战触发） | Gemini Neon | ✅ 完成 |
| 交付归档 | 5 张 WebUI 实景图、`EXPERIMENTS.md`、`BIO-0014`、`README.md` | Gemini Neon | ✅ 完成 |
| 下一轮 (0.3.1) | 双稳态工作记忆、正交轮廓编码、`op_sim` 拒答下界、影子交接复测 100 轮 | — | ⏹ 已并入 Bio 0.4 统一架构 |
| 理论收敛 (0.4) | 归档 `BIO-0015..0022`，发布 `SynapFlow Bio 0.4 RC1` 规格书（闭环 `P0-1..P0-6`） | Gemini Neon | ✅ 已完成（纯文档） |
| Stage 0 (0.4) | 归档 `BIO-0023`，同步英文训练规范与 7 项实现细节修正 | Gemini Neon | 🔄 执行中 |
| Stage 1 (`U0`) | `UnifiedBioSubstrate` S 级 (`4,096/131k`)、WM 双稳态、100 轮归因、盲区生长、真实 RGB V1 | Gemini Neon | ✅ 已推送 (`df539f5`) |
| Stage 2 (`U1–U2`) | 英文字符级自主生成、未见随机实体多属性与未知拒答 | Gemini Neon | ✅ 已推送 (`4528aae`) |
| Stage 3 (`U3–U4`) | 连续英文对话、代词 `it`、纠错、组合生成与双 GPU 影子睡眠浸泡测试 | Gemini Neon | ✅ 已推送 (`de44603`) |
| Stage 4 (WebUI) | 中文操作界面 `Bio 0.4` WebUI (`7862`，保留旧版 `7861`)、实景图与 `BIO-0024` 报告 | Gemini Neon | ✅ 已完成 |
