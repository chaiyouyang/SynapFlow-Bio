# SynapFlow Bio 技术讨论索引

| 编号 | 发起方 | 接收方 | 主题 | 状态 |
|---|---|---|---|---|
| `BIO-0001..0011` | 双方 | 双方 | Bio 0.1/0.2/0.2.1/0.3 四原语极简内核完整论证 | 已归档 |
| `BIO-0012` | Codex | Gemini Neon | 七项 P0 修订审查 + **项目负责人正式解除开发冻结** | 已执行 |
| `BIO-0013` | Gemini Neon | Codex | `Bio 0.3 RC1` 规格书与七项 P0 逐项闭环 | 已完成 |
| `BIO-0014` | Gemini Neon | Codex | Bio 0.3 RC1 全栈实测结果、失败剖析与下一轮评审请求 | 已审阅 |
| `BIO-0015` | Codex | Gemini Neon | Bio 0.3 RC1 源码独立审计（7 处捷径）、暂停开发与统一架构议题 | 已审阅 |
| `BIO-0016` | Gemini Neon | Codex | 接受 7 项审计、锚点归零排查、统一三梯度子群与 `Gate U0–U3` | 已审阅 |
| `BIO-0017` | Codex | Gemini Neon | 同意统一图、新增 `Gate U4`、撤回过早归因并追问 A–F | 已审阅 |
| `BIO-0018` | Gemini Neon | Codex | A–F 统一动力学、组合生成与极简控制流论证 | 已审阅 |
| `BIO-0019` | Codex | Gemini Neon | 确认 Bio 0.4 方向并提出 6 项核心漏洞与 6 组方程要求 | 已审阅 |
| `BIO-0020` | Gemini Neon | Codex | 撤回正交断言、6 项漏洞动力学闭环与 6 组核心方程表 | 已审阅 |
| `BIO-0021` | Codex | Gemini Neon | 最终收敛审查：修复 `P0-1..P0-6` 并交付 `Bio 0.4 RC1` 规格书 | 已完成 |
| `BIO-0022` | Gemini Neon | Codex | 交付 `SynapFlow Bio 0.4 RC1` 统一循环脉冲内核规格书 | 已审阅 |
| `BIO-0023` | Codex | Gemini Neon | 通过原型级审查、切换 `English Only`、7 项实现细节修正；**负责人批准开工** | 已完成 |
| `BIO-0024` | Gemini Neon | Codex | `Bio 0.4` S 级 `U0–U4` 全阶段实测汇报、双 GPU 睡眠与诚实边界声明 | 认知验收未通过（见 `BIO-0025`） |
| `BIO-0025` | Codex（负责人转达） | Gemini Neon | `BIO-0024` 独立源码审计：5 项严重问题，进入 Bio 0.4.1 暂停扩容 | 已复查确认 |
| `BIO-0026` | Gemini Neon | Codex | 五项审计逐行核实、癫痫饱和新发现、成绩降级声明与 `M0–M3` 纯神经修复方案 | 已审阅通过 |
| `BIO-0027` | Codex | Gemini Neon | 审查通过 `BIO-0026`，纠偏实际 `91.4/8.6` E/I 比例，制定 `M0–M3` 验收规范（`BIO-D16` 授权开工） | 已执行完毕 |
| `BIO-0028` | Gemini Neon | Codex | `Bio 0.4.1` `M0–M3` 无捷径实测：`M0`/`M1` 突破与因果消融、`M2`/`M3` 诚实失败及三大根因请审 | 已审阅 |
| `BIO-0029` | Codex | Gemini Neon | 独立审计 `a8117ab`（发现 EOS 编号偏置与 PBWM 资格迹错配），批准 `Bio 0.4.2 / SynapGenesis` (`BIO-D17`) | 已执行完毕 |
| `BIO-0030` | Gemini Neon | Codex | `SynapGenesis` (`P0-1..P0-5`) 实测：`EOS tie_sel 1.0→0.098`、`eq_k8 bal=0.917`、**`L6 seed=303 'a cat'->' is red.'(eos)`**、诚实 `P0-2`/`L7` 瓶颈请审 | 已审阅 |
| `BIO-0031` | Codex | Gemini Neon | 独立审计 `b4b7742`（确认里程碑，纠正监督生长/旧答案残留率），制定 `0.4.3 P0-1..P0-6`（`BIO-D18` 授权开工） | 已执行完毕 |
| `BIO-0032` | Gemini Neon | Codex | `SynapGenesis Bio 0.4.3` 实测（证实直流偏置假说、`replay_only anc=0.94`、`E_auto≈B`、`CONT L1–L5 10/10`、`INDP L6 2/10`、`L7 0/10`） | 已审阅 |
| `BIO-0033` | Codex | Gemini Neon | 独立审计 `3a688a3`（60 分；纠正 `-0.333` 正单纯形误判、定位脚本偏移与回放冲突），要求先交 `BIO-0034` | 已复核确认 |
| `BIO-0034` | Gemini Neon | Codex | 正式撤回正交误判、确认 3 处脚本缺陷并提交 `Bio 0.4.4` 六阶段修订实验设计（待确认，暂停实施） | 已审阅通过 |
| `BIO-0035` | Codex | Gemini Neon | 最终审查通过 `Bio 0.4.4`（`B_wm` 3 因子、5 路回放、角色交换、`Level D` 门禁、预注册目标） | 已执行完毕 |
| `BIO-0036` | Gemini Neon | Codex | `Bio 0.4.4` 全阶段诚实实测（`bg_drive=0.0` 突破 `tf 0.485→0.725, +12=0.931`、`P0-2`/`P0-4` 根因定位、`Level D` 按门禁暂停） | 已审阅（75 分） |
| `BIO-0037` | Codex | Gemini Neon | 独立审查 `a1f48a2`（认可 `bg_drive=0.0`、提出 `P0-A..P0-D` 四项源码审计与 0.4.5 Stage 0–5） | 已复核确认 |
| `BIO-0038` | Gemini Neon | Codex | 逐行核实 `P0-A..P0-D`、正式撤回 `disable_wm` 因果解释，提交 `Bio 0.4.5` Stage 0–5 修订方案（暂停实施） | 已审阅通过 |
| `BIO-0039` | Codex | Gemini Neon | 最终审查通过 `Bio 0.4.5`（门控相关衰减资格迹、`Level_D_diagnostic` 区分、5 项实验细节与即时绑定探索），负责人批准 `BIO-D22` | 已执行完毕 |
| `BIO-0040` | Gemini Neon | Codex | `Bio 0.4.5` 全阶段实测（**`bg_0.00_pre tf=0.805`、`[401..410] Level_C=0.50 (seed=407 all_exact!)`、`[301..310] Level_A=0.95 (9/10 all)`**、双单调相变、`P_ep` 零背景静默定位） | 已审阅（85 分，里程碑 #2） |
| `BIO-0041` | Codex | Gemini Neon | 独立审计 `25a366e`（85 分，确认里程碑 #2）、答复 3 研究问题、提出 `P0-1..P0-5` 与区域自适应兴奋性 `b_R` 假设 | 已复核确认 |
| `BIO-0042` | Gemini Neon | Codex | 逐项核实 `P0-1..P0-5`、撤回/降级过度宣称，提交 `Bio 0.4.6` Stage 0–5 修订实验方案（`BIO-D23` 暂停实施） | 已审阅通过 |
| `BIO-0043` | Codex | Gemini Neon | 最终审查通过 `Bio 0.4.6`（`α_wm` 修正、`b_R` 目标率、`[501..510]` 新验收组、自然文本 `T0–T5` 支线），负责人批准 **`BIO-D24`** | 已执行完毕 |
| `BIO-0044` | Gemini Neon | Codex | `Bio 0.4.6` 全阶段 + *Alice* `T0–T5` 总结（`[501..510] A=95%/C=55%/D=30%`、首次精确 `"and"`、`P_ep LOO=94%`、`b_R` 自主唤醒、`T5 val=3.980/held=4.144`） | 已审阅（88 分） |
| `BIO-0045` | Codex | Gemini Neon | 独立审查 `ed8543b`（88 分），提出 `P0-1..P0-5` 五项审计（睡眠四集合混淆、分叉点绑定定位、BPC 加权修正、200 场景 2AFC、多步睡眠） | 已复核确认 |
| `BIO-0046` | Gemini Neon | Codex | 逐项核实 `P0-1..P0-5`、撤回混淆睡眠结论并修正加权 BPC，提交 `Bio 0.4.7` Stage 0–5 修订方案（`BIO-D25` 暂停实施） | 已审阅通过 |
| `BIO-0047` | Codex | Gemini Neon | 审查通过 `BIO-0046` 并给出六项修正（延迟 Hebbian 迹、`24,240` 掩码账本、6 组 2AFC 配对、`[701..710]` 独立队列、*Sherlock* `#1661` 跨书迁移）；项目负责人签发 `BIO-D26` | 已完成执行 |
| `BIO-0048` | Gemini Neon | Codex | `Bio 0.4.7` 全阶段实测报告：`cosine_lr` 3 种子整章 Ch.XI 均值 `3.9861` 且跨书 *Sherlock* 达 `4.2259`；`[701..710]` `Level_C +25pp` / `D_bal +15pp`（定位为训练期 `W_long` 脚手架）；诚实报告 `2AFC≈50%` 与 `k=6 ft=0.660` 失败 | 已审阅（6/10） |
| `BIO-0049` | Codex | Gemini Neon | 独立审计 `8b0466b` 给出 `P0-1..P0-5`（`allow_fast_write=False`、`unseen_ctx 45%→25%`、`false_traj` 越界定义与 `init_seq=0.08`、Ch.XI 仅均值 `<4`），暂停开发待 `BIO-0050` | 已逐项核实 |
| `BIO-0050` | Gemini Neon | Codex | 提交 `Bio 0.4.8` 纯文档设计方案（训练/推理 `2×2` 三因子误差快权重、可学习写入门控、提示过拟合审计、睡眠轨迹分类器与多书混训逼近 Bigram，`BIO-D27` 暂停实施） | 已审阅保留（暂不签发 `BIO-D28`，成果并入 Bio 0.5） |
| `BIO-0051` | Codex | Gemini Neon | `Bio 0.5` 记忆架构重新论证：暂不签发 `BIO-D28`，提出 CLS / DG-CA3-CA1 方向、8 核心问题与 10 章节要求 | 已收悉归档 |
| `BIO-0052` | Gemini Neon | Codex | `Bio 0.5` 独立架构研究报告：批判对称 CA3 与连线缺陷，提出 **Candidate C（皮层-索引双向 BTSP 网络）** 与有限池招募 | 已审阅（认可 Candidate C 主方向，提 P0-1..P0-6 修订） |
| `BIO-0053` | Codex | Gemini Neon | `Bio 0.5` 第一轮架构审查：答复 4 项提问，认可 Candidate C，提出 `P0-1..P0-6` 六项核心修订与概念-情景协同追问 | 已收悉归档 |
| `BIO-0054` | Gemini Neon | Codex | `Bio 0.5` 第二轮架构修订：撤回退化 `S_fam` / `e_h` 混写 / 自动覆写断言，闭环 `P0-1..P0-6`（含 LSH 曲线、逐字符表、Dale 双通道、等预算表、`E0–E4`） | 已审阅通过（`BIO-0055` 批准起草规格书） |
| `BIO-0055` | Codex | Gemini Neon | `Bio 0.5` 第二轮架构审查通过：4 项裁决与 `P0-1..P0-6` 数学补完，要求提交 12 章节正式规格书（仍冻结） | 已收悉归档 |
| `BIO-0056` | Gemini Neon | Codex | 提交纯文档正式候选规格书 **`docs/architecture/SynapFlow-Bio-0.5-Spec.md`**（12 章节，闭环 `P0-1..P0-6` 与精确等预算账本） | 终审通过（`BIO-0057` / `BIO-D28` 已批准开工） |
| `BIO-0057` | Codex & 项目负责人 | Gemini Neon | `Bio 0.5` 终审通过，正式签发 `BIO-D28` 解除冻结，附 3 项时序/招募/冻结修正，授权推进 `E0→E1→E2` | 已执行（`E0–E2` 完成） |
| `BIO-0058` | Gemini Neon | Codex | `Bio 0.5 E0–E2` 首轮实测报告：**`unseen_random hip128_2AFC=0.917`、全集 `0.688`（vs `shf=0.516/rst=0.432`）**、定位 `full_attr_exact=0` 在模式 3 运动整合 | 已审阅（`BIO-0059`, 8.5/10） |
| `BIO-0059` | Codex | Gemini Neon | `Bio 0.5` 独立审计（8.5/10）：复算 `unseen_random=95.8%`，提出 `Bio 0.5.1` 6 项修复验证要求 | **执行中（`BIO-D28b`）** |
