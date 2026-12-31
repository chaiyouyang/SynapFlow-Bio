# Changelog

## v0.4.7 — SynapGenesis (2026-12-30) — `BIO-0047` / `BIO-D26` 整章跌破 4.0 BPC、跨书 *Sherlock* 迁移与 Fast Hebbian 全面因果审计
- 新增隔离包 `src/synapflow_bio/bio047/`（同步/延迟 Fast Hebbian Binding，`mask_c2o=24,240` / `ctx_rec_plus_c2o=42,472` 独立账本、Dale 符号与 `W_long` 冻结不可变、零目标注入；严格四集合互斥睡眠 CI 校验与 `k=1/3/6` 吸引子链；真实动力学 `P_ctx` 状态交换；余弦学习率衰减与整章评测辅助）；全量 **`pytest 89/89 passed`**，零语料入库。
- **Stage 5 3 种子整章 *Alice* + *Sherlock Holmes* (`#1661`) `2×2` 跨书迁移**：`cosine_lr` 3 种子均值达 **`val_full=3.9861 BPC`（完整第 XI 章首次 3 种子均值低于 `4.0`，单种子 `3.9557 / 4.0020 / 4.0006`，`-0.487` vs `unigram`）**、`held_full=4.0434`、跨书 *Sherlock* `95,177` 字符（冻结 `W_long` `drift=0.0`）达 **`4.2259 BPC`**（`-0.220` vs *Alice*-train `unigram`，`-0.089` vs `const_low_lr`）；`region_adapt_cosine` 获最低在线加权 `3.9768 BPC`。
- **Stage 3 `[701..710]` 严格配对与 `[501..510]` 历史复测**：`fast_hebbian_only` 将全新 `[701..710]` `Level_C` 从 `0.150 (0/10)` 拉升至 **`0.400 (3/10)`**、`Level_D_bal` 从 `0.100` 拉升至 **`0.250`**；历史 `[501..510]` `Level_C` 达 **`0.650 (4/10, s=506 unseen=1.00)`**。因果消融 `disable_fast_exact` 不降反平/略升，**诚实定位增益源于训练期 `W_long` 脚手架效应**。
- **Stage 2B 分叉点诊断与真实因果 `P_ctx` 状态交换**：`fast_hebbian_only` 在 `Level_D_diag` 与 `Level_D_bal` 均胜 `preT_no_wm`（`+5 pp`, `cmw +0.15`, `swap_flip +0.05`，打破 `blue 11/20→2/20` 坍缩）；`scheduled_rollout_only` 与 `combined` 均退化（`0.10–0.15`）。
- **Stage 2A 200 场景即时绑定（诚实未通过）**：零样本与课程后 `eta_h ∈ {0.45, 2.0, 5.0}`（130 组 / 26,000 场景）全臂 `2AFC=0.491–0.511`，排除步长过小假设，定位为前/后突触内容与角色对齐瓶颈。
- **Stage 1/4 严格四集合互斥睡眠 + `k=1/3/6`（诚实未通过）**：`no_replay` `0.56→0.16→0.00`；`cued_k1/k3/k6` 全部 `p3=0.00` 且越界/静默率（`out_of_alphabet_or_silent_rate`，原记作 `false_traj_rate`）从 `0.043 → 0.283 → 0.660`；`raw_text_replay` 保持 `p3=0.40` 但覆盖清空 `SET_ADDED=0.00`（且 `init_anchor_seq=0.08`, 全组 `p3_anchor_seq_abs=0.00`）。提交 **`BIO-0048`**，经 `BIO-0049`（`6/10`）审计后进入 `Bio 0.4.8` 纯文档设计（`BIO-0050` / `BIO-D27`）。

## v0.4.6 — SynapGenesis (2026-12-30) — `BIO-0043` / `BIO-D24` 四实体突破、区域自适应兴奋性与 *Alice* 自然文本双遍通读
- 新增隔离包 `src/synapflow_bio/bio046/`（`P_ep` 全零硬拒写与 `<90%` 无效守卫、解耦 `2×2` WM 策略×内容、可学习残差 `α_wm` 局部敏感度近似与 `zero_evolving` 对照、`region_adaptive` 慢速兴奋性 `b_R` 与 `theta` 正交开关、BPC / n-gram 基线与紧凑检查点）；消除每 tick 9 处 CUDA `.item()` 阻塞（提速 `1.35×`）；全量 **`pytest 82/82 passed`**。
- **Stage 1B（20 种子历史配对 `[401..410]+[301..310]`）**：`pre_centered_elig` 单因素将 `Level_D_diagnostic` 从 **`0/80 (0.000, tf=0.679)` → `23/80 (0.288, tf=0.907)`**，`Level_B` 升至 **`0.775 (11/20)`**，`Level_C` 升至 **`0.500 (5/20)`**；同快照 `preT_soft_wm` 首次在全部 4 等级优于推理期 `disable_wm`（`+7.5 ~ +20.0 pp`）。
- **Stage 2（`1d60711`）**：`2a` 拆解 `P0-2` 内容（`-6.5 pp`）与策略（`-8.0 pp`）；`2b` 证实 `learnable_zero_init` 可逃逸死锁（`Level_D 4/5 >0.01, α=0.041`），`learnable_small_init=0.250` 优于 `fixed_high=0.150`；`2c` 四槽 `MI=0.779≈rand=0.779` 证实 `P0-3`。
- **Stage 3（`512712a`）**：纯自然传播 `ep_L4_lowbg_006` 彻底解决 `P_ep` 静默（`cov=1.00, rank=18.32, LOO=94.0%, same_last_cos=0.533` 优于直连捷径 `0.801`）；门禁后单帧睡眠仍为 `p3=0.00`。
- **Stage 4（`460be20`）**：`5×2 b_R × theta` 全 50 次 `eval_freeze_ok=True`；`region_adaptive` 自主唤醒 `b_ep=0.133 / ep_nz=0.977`；`global_zero__theta_OFF tf4=0.893`；`global_low_003__theta_ON` 均衡最佳（`tf4=0.878, L_C=0.700, ep_nz=0.985`）。
- **Stage 5 全新独立验收 `[501..510]`（`d653c84`/`ba5cdfe`）**：`preT_no_wm` 达 **`A=0.950 (9/10), C=0.550 (4/10), D=0.300 (12/40, seed=509 3/4)`**，并**首次精确生成 `"and"` 组合句**（`seen_and_exact=0.050, tf=0.835`）；`cand (α=0.10+global_low)` 达 `B=0.700 (5/10), D_unseen=0.250`（`α_final` 自主降至 `0.075`）。
- **自然文本 *Alice's Adventures in Wonderland* `T0–T5`**（零语料入库，`alice_in_git=0`）：低学习率 `0.05/0.010` 彻底消除 `T2` 退化，整本双遍 `T5` 达 **`online=3.897 (28.1%), fp=4.038 (28.5%), val=3.980, held=4.144 (-0.342 vs unigram)`**，峰值显存仅 `26.6 MiB`。提交 **`BIO-0044`**。

## v0.4.5 — SynapGenesis (2026-12-30) — `BIO-0039` / `BIO-D22` 零背景相变、软泄漏门控与双队列 20 种子验证
- 新增隔离包 `src/synapflow_bio/bio045/`（统一 `step_frame_with_wm()` 管线、位置索引 RNG、门控相关衰减连续软泄漏门控、5 种容量透明槽位架构、中心化/局部竞争情景编码与有界 Wilson/bootstrap CI）；全量 **`pytest 75/75 passed`**（含 5 项 `P0-B` 强制 WM CI）。
- **Stage 1 & 2（开发种子 `[201..205]`）**：完整 5 档 `bg_drive` 呈双单调相变——`0.24 → 0.00` 下 4 句 `tf` 从 `0.405 → 0.683`（叠加 `pre_centered_elig` 达 **`0.805 ± 0.053`**），`Level A/B/C` 从 `0.50/0.00/0.00 → 0.80/0.70/0.50`（`bg_0.00_ffdc Level_A=1.00`）；双隔离未见后缀探针呈反向趋势（`0.778 → 0.312`）；`P0-C` 显示 `bg=0.0` 将 `Level_B r/b` 分叉从 `0.20 → 0.80`（`tie 0.18→0.03`）。
- **Stage 3（`82112aa`）**：`bg=0.0` 将 `ideal_gate_diag` 拉升至 `equal_freq=0.940 / role_swap=0.830 / r-b-y-p d18=0.910`；四槽真正正交（`scos=-0.00, went=1.39`）；`d18` 上 `soft_gated_decay=0.310 > frozen=0.220 > no_wm=0.140`；但 `equal_freq/role_swap g16` 仍停滞（`level_d_formal_pass=False`）。
- **Stage 4（`d884aa2`）**：诊断发现 `bg=0.0` 单帧 `8 tick` 下二跳 `P_ep` 完全静默（`ep_act=0`），三种编码均退化至 `loo=0.050`，内部微睡眠与 `no_replay` 均为 `0.04`。
- **Stage 5（双队列 20 种子）**：独立验收 `[401..410]` **`Level_C=0.500`**（**`seed=407 all_exact=1.00`: `'a cat'→' is red.', 'a dog'→' is blue.'`**）、`Level_A=0.650 (rebinding=1.000)`、`Level_B=0.250`；历史 `[301..310]` **`Level_A=0.950 (9/10 all_exact)`**、`Level_B=0.300 (seed=306 all_exact=1.00)`、`Level_C=0.100`；`Level_D_diagnostic=0.000`（未校准 WM 驱动干扰）。提交 **`BIO-0040`**。

## v0.4.4 — SynapGenesis (2026-12-30) — `BIO-0035` / `BIO-D20` 严谨诊断、内部回放审计与 `bg_drive=0.0` 突破
- 新增隔离包 `src/synapflow_bio/bio044/`（固定稀疏 `B_wm` 三因子反馈、`P_ep` 稀疏脉冲线索与五路仿生睡眠、固定 `131,072` 预算罕见事件保护修剪重组、前馈直流抵消与预中心化资格迹、64 模板零重叠只读探针）；全量 **`pytest 69/69 passed`**。
- **`P0-1`**（`4ae5dc0`）：`shuffled_labels` 精确落于随机基线（`0.188–0.275`）；重大发现仅将 **`bg_drive` 从 `0.24` 归零为 `0.0`** 即把 4 句 `tf_acc` 从 `0.485` 提至 **`0.725 ± 0.069`（`+24.0 pp`）**，`main_4 [+4/+8/+12/+16]` 达 **`1.000 / 0.984 / 0.931 / 0.755`**，`equal_len_4 [+4/+8]` 达 **`0.998 / 0.961`**。
- **`P0-2`**（`46cca95`）：`ideal_gate_diag` 在全部 4 场景及英文延迟阶梯达 `0.690–0.890 / 0.742`；自主门控（`B_wm` 三因子、PBWM、惊喜度）均未在 `gap=16` 稳定击败 `frozen_gate` 与 `no_wm`，触发 `BIO-0035 §3` 停止门禁 **`pause_level_d = True`**。
- **`P0-4`**（`b6333bd`）：严格分离键与输出符号后 `no_replay` 锚点归零；`endogenous/spontaneous/random_noise` 均为 `0.00`，反缓存审计揭示原始 `top-16 P_ep` 线索两两余弦高达 `0.9674` 且覆盖后自我巩固只强化当前胜出者。
- **`P0-3`**（`65ceb9d`）：严格 `131,072` 等预算下 `low_contrib_prune_local_err_regrow` 达 **`0.762 ± 0.025`**，略优于 `fixed_131k`（`0.750`）与随机重组（`0.725`），追平 `fixed_133760`。
- **`P0-5`**（`8128d66`）& **`P0-6`**：10 种子 `Level A–C`（`Level D` 按门禁暂停）`seen_exact = 0.350 / 0.200 / 0.050`（`seed=306 Level_A all_exact=1.00`, `seed=308 Level_C 'a cat'→' is red.'(eos)`，`cut_ctx=0.00`, `CI_sil=100%`）；提交 **`BIO-0036`**。

## v0.4.3 — SynapGenesis (2026-12-30) — `BIO-0031` / `BIO-D18` 表征诊断、自主生长与 10 种子连续学习
- 新增隔离包 `src/synapflow_bio/bio043/`（严格 S 级 `4,096` 神经元；新增 `P_ctx` 稀疏竞争、局部反赫布去相关、快慢双池、严格零目标标签 `autonomous_sprout_synapses`、成熟 E/I 保护掩码与课程 PBWM 显著性/熵正则）。
- **`P0-1`**（`2348c9f`）：证实正向直流偏置遮蔽假说（`sp_raw=0.856` 而 `sp_cen=-0.333`, `eff_rank=2.99/3.00`）；`combined_all` 将 4 句 `tf_acc` 从 `0.300` 提至 **`0.434 ± 0.035`**（peak `0.500`）。
- **`P0-2`**（`8f78b86`）：`ideal_gate_diag=0.903 ± 0.040 (cf=0.830)` 证实下游脉冲记忆通路完好；`autonomous_pbwm=0.538` 仍诚实未通过。
- **`P0-3`**（`19061ca`）：5 组严格生长对照（`A=0.567, B_fixed_133k=0.608, C_random=0.625, D_supervised=0.692, E_autonomous=0.608 ± 0.042`）。
- **`P0-4`**（`e5afee3`）：3 独立集 × `2×2` 独立消融，`replay_only anchor=0.94→0.94→0.94, upd_new=1.00→0.94, old_res=0.00`；`protect_only` 单用不足以防遗忘。
- **`P0-5/P0-6`**：**10 配对种子 `[301..310]`** 下单一持续网络 `CONT L1–L5` **`10/10 (100%, tie=0.000)`**；`INDP L6` **`2/10 (' is red.'(eos), pfx=4.5±3.0/8.0)`**；`CONT L6` 与 `L7` 均 `0/10`；全量 **`pytest 62/62 passed`**，同步中英文 README 并提交 **`BIO-0032`**。

## v0.4.2 — SynapGenesis (2026-12-30) — `BIO-0029` / `BIO-D17` 单变量修复与渐进验证
- 底层仿生学习算法正式命名为 **SynapGenesis（突触创生）**，新增隔离包 `src/synapflow_bio/bio042/`（支持群体编码 `k∈{1,4,8}`、ID 置换、TTFS 平局裁决、token 无关侧向抑制 WTA、输出频率稳态、真实有界突触萌芽、显式 4 动作 on-policy PBWM 与低维 TD-critic）。
- **`P0-1`**（`2c77e0a`）：同快照证实 `<EOS>` 编号偏置（`lowest_id tie_sel=1.000, mean_len=1.21` → `ttfs_tie tie_sel=0.098, mean_len=10.76`）。
- **`P0-3`**（`f01d8fa`）：严格 `4,096` 等预算下 `k=8` 显著跃升（`eq_k8_pop_homeo bal=0.917, tie=0.111, sent_tf=0.431`；`eq_k8_pop_wta tie=0.028, loss=0.92`）；揭示 `WTA+homeo` 负交互。
- **`P0-4`**（`2803e0b`）：5 种子 `M1` 重定义验证，`hybrid_growth intact=0.658` vs `silence=0.000` / `cut_ctx=0.058` / `freeze_hidden=0.583` / `no_growth=0.567`；`rand10=0.98/rev=0.98`。
- **`P0-2`**（`45483c6`）：修复 4 动作 on-policy 策略-资格迹一致性与独立 `shuffle_rng`，诚实记录 `0.25^17` 探索死锁（`lowdim=0.528 / frozen=0.523 / shuffled_M=0.514`）。
- **`P0-5`**：**纯脉冲零捷径首次自主输出 `'a cat' → ' is red.' (eos)`**（`L1–L3 3/3`, `L4 v1=3/3`, `L5 v2=3/3`, `L6 v2 seed=303 8/8 exact`）；诚实保留 `L6 1/3` 与 `L7 0/3`（`ctx_sep_cos=0.967`）。
- 全量 **`pytest 56/56 passed`**，同步中英文 README 并提交 **`BIO-0030`**。

## v0.4.1 (2026-12-30) — `BIO-0027` / `BIO-D16` 无捷径底层验证
- 新增隔离包 `src/synapflow_bio/bio041/`（单路径 `spike_hist` 延迟投递、严格延迟 `syn_z_pre`、Dale 与成熟 `I→E` 冻结、全张量 `eval_context()`、AST 反作弊扫描与纯离散脉冲计数解码）；保留 `bio03/`、`bio04/` 与 `7861/7862` WebUI 不变。
- **`M0` 通过**（`5c78e1d`）：实证 `legacy_91_9|cal=0`（`E=0.2352, cos=0.741`）vs `balanced_80_20|cal=0`（`E=0.1470, cos=0.704`）vs `balanced_80_20|cal=1|g=1.0`（`E=0.0236, I=0.0191, sat=0.000, χ=0.057, cos=0.249`）。
- **`M1` 收敛并通过因果消融**（`6736fa9`）：`frozen_random=0.000` vs `hybrid loss 4.900→1.477`（`intact=0.485`, `1_silence_char_out=0.000`, `2_cut_ctx_to_out=0.273`, `4_freeze_hidden_retrain=0.424`, `5_disable_wm_rec=0.394`）；暴露离散不应期天花板 + 高频类偏置引发 `tie_rate=0.50–0.58`。
- **`M2` 诚实未通过**（`7301633`）：保留 `v1`/`v2` 双份失败数据，1-bit 回合末 REINFORCE 高方差坍缩至常数 `W/M` 策略（`trained_PBWM=0.495 vs frozen=0.449 vs shuffled=0.472`）。
- **`M3` 序列生成诚实未通过 / CI 静默审计通过**：`loss 4.362→2.636`, `seen_exact=0.000 / char_acc=0.043`, `unseen_prefix=0.000`, `eos=100%` 过早终止坍缩，`theta=1e6` 静默审计 `1.000 (12/12)`。
- 全量 **`pytest 49/49 passed`**，提交 `BIO-0028` 供 Codex 审查 `Bio 0.4.2` 改进方案。

## v0.4.0-rc1 (2026-12-29)
- 按 `BIO-0023` 交付 `UnifiedBioSubstrate`（S 级：`4,096` 神经元 / `131,072` 突触 / `4` 树突分支 / `4` 双稳态工作记忆槽 / `4,096` 情景槽 / 硬顶 `8,192`），纯英文字符级 I/O，零 `slot_texts`、零硬编码语义规则。
- 落实全部 7 项数学修正（预测先封存、WM 互斥竞争与中性态 `0.80`、普通静默神经元冷启动、成熟 `I→E` 冻结掩码、中心化抗噪盲区生长、双源绑定去重验证、`COMPRESS_ONLY` 仅改影子副本）。
- 完成 36/36 `pytest`、`U0–U4` 3 种子双 GPU 验证、100 轮 Bio 0.3 三因归因、36 周期双 GPU 影子睡眠浸泡及中文 WebUI（端口 `7862`，保留旧版 `7861`）。

## v0.3.0-rc1 (2026-12-29)
- 定稿并归档 `SynapFlow Bio 0.3 RC1` 极简内核规格书（`BIO-0012` / `BIO-0013`）。
- 实现四原语 GPU 内核（`bio03/kernel_gpu.py`）、`MiniGrid` 纠缠感知环境（`bio03/minigrid_world.py`）、GPU 1 异步巩固器（`bio03/sleep_consolidator.py`）。
- 完成 23/23 单元测试、Exp 0–6 全栈 3 种子基准验证、52 周期双 GPU 稳定性护栏实测及中文 WebUI（含 Bio World 页签与 5 张实景截图）。
- 修复 `worker_gpu1.py` 在 `cuda:1` 冷启动前调用 `reset_peak_memory_stats` 的顺序 bug。
