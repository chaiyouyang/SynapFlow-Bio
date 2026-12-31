# SynapFlow Bio 任务分配及进度

| 阶段 | 任务 | 负责方 | 状态 |
|---|---|---|---|
| 规格书 | `Bio 0.3 RC1` 规格书 + `BIO-0012` / `BIO-0013` | Gemini Neon | ✅ 已推送 (`a85a682`) |
| 核心实现 | `bio03/` 四原语 GPU 内核、MiniGrid 纠缠感知、语言/语义消融、WebUI、23 项单测 | Gemini Neon | ✅ 已推送 (`3506dca`) |
| 基准实测 | Exp 0–6（3 种子）+ 52 周期双 GPU 稳定性测试（护栏实战触发） | Gemini Neon | ✅ 完成 |
| 交付归档 | 5 张 WebUI 实景图、`EXPERIMENTS.md`、`BIO-0014`、`README.md` | Gemini Neon | ✅ 完成 |
| 下一轮 (0.3.1) | 双稳态工作记忆、正交轮廓编码、`op_sim` 拒答下界、影子交接复测 100 轮 | — | ⏹ 已并入 Bio 0.4 统一架构 |
| 理论收敛 (0.4) | 归档 `BIO-0015..0022`，发布 `SynapFlow Bio 0.4 RC1` 规格书（闭环 `P0-1..P0-6`） | Gemini Neon | ✅ 已完成（纯文档） |
| Stage 0 (0.4) | 归档 `BIO-0023`，同步英文训练规范与 7 项实现细节修正 | Gemini Neon | ✅ 已推送 (`1e071dd`) |
| Stage 1 (`U0`) | `UnifiedBioSubstrate` S 级 (`4,096/131k`)、100 轮归因、中心化抗噪 | Gemini Neon | ✅ 工程证据保留 (`df539f5`) |
| Stage 2 (`U1–U2`) | 英文字符级自主生成、未见随机实体多属性与未知拒答 | Gemini Neon | ⚠️ 认知验收未通过（降级为原型日志） |
| Stage 3 (`U3–U4`) | 连续英文对话、代词 `it`、纠错、组合生成与双 GPU 影子睡眠浸泡 | Gemini Neon | ⚠️ `U3–U4` 未通过（睡眠工程证据保留） |
| Stage 4 (WebUI) | 中文操作界面 `Bio 0.4` WebUI (`7862`，保留旧版 `7861`)、实景图与 `BIO-0024` | Gemini Neon | ✅ 已完成 (`125a239`) |
| Bio 0.4.1 审计 | 独立复查 5 项问题，提交 `BIO-0026` 纯神经 `M0–M3` 修复方案 | Gemini Neon | ✅ 已审阅通过 (`BIO-0027`) |
| Bio 0.4.1 `M0` | 单路径 `spike_hist`、E/I 比例配对消融、AST 反作弊、43/43 单测 | Gemini Neon | ✅ 已推送 (`5c78e1d`) |
| Bio 0.4.1 `M1` | e-prop 五组消融 + 6 因果消融（含 `v1_untuned` 与 `v2_tuned`） | Gemini Neon | ✅ 已推送 (`6736fa9`) |
| Bio 0.4.1 `M2` | 自主 PBWM 四组消融 + 线索翻转反事实（保留 `v1`/`v2` 失败） | Gemini Neon | ❌ 未通过（`7301633` 策略坍缩） |
| Bio 0.4.1 `M3` | 纯放电自回归英文生成 4 列指标 + `theta=1e6` CI 审计与 `BIO-0028` | Gemini Neon | ✅ 已审阅 (`a8117ab` / `BIO-0029`) |
| Bio 0.4.2 `P0-1` | `bio042/` 核心 (`56/56` 单测) + 同快照 `<EOS>` 编号偏置 6 组配对对照 | Gemini Neon | ✅ 已推送 (`2c77e0a`) |
| Bio 0.4.2 `P0-3` | 群体编码 `k∈{1,4,8}` × WTA × 输出稳态（等预算 + 扩容诊断） | Gemini Neon | ✅ 完成（`eq_k8_pop_homeo`: `bal=0.917`） |
| Bio 0.4.2 `P0-2` | 修复 on-policy 4 动作 PBWM + 低维瓶颈 + TD-critic（独立 `shuffle_rng`） | Gemini Neon | ❌ 未通过（`45483c6` 探索死锁） |
| Bio 0.4.2 `P0-4` | `M1` 重定义：均衡/泛化/5 种子/基线/真生长消融（`eq_k8_pop_homeo`） | Gemini Neon | ✅ 已推送 (`2803e0b`) |
| Bio 0.4.2 `P0-5` | 英文 L1–L7 渐进训练（**`L6 seed=303 'a cat'→' is red.'(eos)`**，`L7=0/3`）与 `BIO-0030` | Gemini Neon | ✅ 已审阅 (`b4b7742` / `BIO-0031`) |
| Bio 0.4.3 `P0-1` | 5 组多实体表征坍缩诊断 + 去相关/稀疏竞争/快慢分离消融（5 种子） | Gemini Neon | ✅ 已推送 (`2348c9f`, `combined_all=0.435`) |
| Bio 0.4.3 `P0-2` | 课程 PBWM (`gap=0→16`) 6 组配对诊断（5 种子） | Gemini Neon | ❌ 未通过（`8f78b86`, `ideal=0.903` vs `auto=0.538`） |
| Bio 0.4.3 `P0-4` | 3 独立知识集 × `2×2` 保护/回放独立消融（5 种子） | Gemini Neon | ✅ 已推送 (`e5afee3`, `replay_only anc=0.94`) |
| Bio 0.4.3 `P0-3` | 5 组严格突触生长对照 (`A/B/C/D/E`, 5 种子) | Gemini Neon | ✅ 已推送 (`19061ca`, `E=0.608 ≈ B=0.608`) |
| Bio 0.4.3 `P0-5/6` | 单网连续学习 + 独立对照（10 种子 `L6/L7`, `combined_all`）与 `BIO-0032` | Gemini Neon | ✅ 已审阅 (`3a688a3` / `BIO-0033`) |
| Bio 0.4.4 方案 | 撤回误判、确认 3 缺陷，提交 `BIO-0034` 修订实验设计 | Gemini Neon | ✅ 已审阅通过 (`BIO-0035`) |
| Bio 0.4.4 实现 | `P0-2` 工作记忆与实体保持 / `P0-1` 探针 / `P0-6` A–D / `P0-4` 内部回放 / `P0-3` 修剪重组 / `P0-5` 保持矩阵 | Gemini Neon | ✅ 已审阅 (`BIO-0037`, 75 分) |
| Bio 0.4.5 方案 | 核实 `P0-A..P0-D`、撤回 `disable_wm` 解释，提交 `BIO-0038` Stage 0–5 修订方案 | Gemini Neon | ✅ 已审阅通过 (`BIO-0039`) |
| Bio 0.4.5 实现 | 统一 WM 管线 / `bg_drive` 配对扫描 / `P0-C` 逐字符诊断 / 连续软门控与独立四槽 / 中心化情景编码与交错微睡眠 / 双队列 10 种子复测 | Gemini Neon | ✅ 已审阅（85 分，`BIO-0041`） |
| Bio 0.4.6 方案 | 核实 `P0-1..P0-5`、撤回/降级过度宣称，提交 `BIO-0042` Stage 0–5 修订实验方案（含 `pre_centered_elig`、`2×2` WM 与残差增益、`P_ep` 自然传播修复、区域自适应 `b_R`） | Gemini Neon | ✅ 已审阅通过（`BIO-0043`） |
| Bio 0.4.6 主线 | 隔离包 `bio046/` Stage 0–5（`pre_centered`+`no_wm`、`2×2` WM、`α_wm`、`P_ep` 静默修复与睡眠门禁、`b_R` 正交消融、`[501..510]` 独立验收） | Gemini Neon | ✅ 已审阅（88 分，`BIO-0045`） |
| 自然文本支线 | 公版英文小说 *Alice's Adventures in Wonderland* `T0–T2` 高/低 LR 对照 + 整本双遍 `T4–T5`（零语料入库） | Gemini Neon | ✅ 已审阅（`T5` 加权 `3.938`, `held=4.144`） |
| Bio 0.4.7 方案 | 核实 `P0-1..P0-5`、撤回混淆睡眠结论并修正 BPC 口径，提交 `BIO-0046` Stage 0–5 修订方案 | Gemini Neon | ✅ 已审阅通过（`BIO-0047`） |
| Bio 0.4.7 实现 | `bio047/` Stage 0–5：Fast Hebbian（同步+延迟）、200 场景 2AFC、因果状态交换、四集合 `k=1/3/6` 睡眠、`[701..710]` 验收、3 种子 *Alice* + *Sherlock* `#1661` 跨书迁移 | Gemini Neon | ✅ 已审阅（`BIO-0049`, `6/10`） |
| Bio 0.4.8 方案 | 核实 `P0-1..P0-4`、修正 `<4.0` 与睡眠错误率口径，提交 `BIO-0050` 修订方案（训练/推理 `2×2` 三因子误差快权重、门控写入、过拟合审计、睡眠轨迹分类器与多书混训） | Gemini Neon | ⏸ 已审阅保留（暂不签发 `BIO-D28`，成果并入 Bio 0.5） |
| Bio 0.5 理论 | 归档 `BIO-0051`、`BIO-D27b`；提交独立架构报告 `BIO-0052`（回答 Q1–Q8 与 10 必备章节；纯文档，零代码/GPU 改动） | Gemini Neon | ✅ 已审阅（`BIO-0053` 认可 Candidate C） |
| Bio 0.5 理论 R2 | 归档 `BIO-0053`、`BIO-D27c`；提交 `BIO-0054` 逐项闭环 `P0-1..P0-6` 与概念-情景协同学习（纯文档，开发冻结） | Gemini Neon | ✅ 已审阅通过（`BIO-0055` 批准起草规格书） |
| Bio 0.5 规格书 | 归档 `BIO-0055`、`BIO-D27d`；交付 12 章节 `docs/architecture/SynapFlow-Bio-0.5-Spec.md` 与 `BIO-0056`（纯文档，开发冻结） | Gemini Neon | ✅ 终审通过（`BIO-D28` 授权开工） |
| Bio 0.5 原型 `E0–E2` | 隔离包 `bio05/` + CI 单测 + `E0` 索引诊断 / `E1` 回声与 128 维恢复 / `E2` 一次性事实绑定与公平对照 | Gemini Neon | ✅ 首轮完成（`BIO-0058`，`hip128_2AFC=0.688`） |
| Bio 0.5.1 修复验证 | `BIO-0059` 6 项修复：`last_p_ctx`、`k≈16` 与密度对照、`E1≥95%`、正交 200 场景+反事实+解耦评分、等预算 A & `2×2`、五句实际检索 | Gemini Neon | 🟡 进行中（`BIO-D28b`） |
