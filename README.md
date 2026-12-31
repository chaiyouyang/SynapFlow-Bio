# SynapFlow Bio

**简体中文** | [English](README.en.md)

SynapFlow Bio 研究一个问题：**一个从零训练的脉冲神经网络，能否只读一次就记住新事实，隔几句再准确说出来？** 我们把这套局部学习算法称为 **SynapGenesis（突触创生）**。实验使用英文字符，不加载预训练权重，不使用 Transformer 或跨时间反向传播（BPTT）。

[Bio 0.5 候选规格书](docs/architecture/SynapFlow-Bio-0.5-Spec.md) · [Bio 0.4.7 源码](src/synapflow_bio/bio047/substrate.py) · [原始数据](results/bio_0.4.7/) · [复现实验](#复现-bio-047) · [研发日志](collaboration/PROGRESS.md)

**E2 已冻结。** 仅靠最近 8 个字符的缓存就能答对新版 1,280 题中的 1,220 题。E2 无法区分表面续写与实体绑定。下一阶段只验收留出句式上的表征不变性和 R-Bind 相对最强基线的优势。[勘误与验收标准](docs/papers/BIO-R04.md)

**Bio 0.5 首轮实测** · [中文论文](docs/papers/) · [下载 Word](docs/papers/SynapGenesis-Bio-0.5-zh.docx) · [实验数据](results/bio_0.5/)

在 96 个场景中，默认模型的内部二选一得分为 68.8%，输出层得分为 45.3%，完整属性生成正确 0 次。下文保留 Bio 0.4.7 的语言实验结果。

## Bio 0.5 怎样验证一次性记忆

假设网络只读一次 `Dax is red. Niv is blue.`，中间再插入几句干扰内容。给出 `Dax is `，它能否续写 `red.` 并自主停止？如果把两种颜色对调，答案能否跟着改变？这是任务示例。严格的配对交换测试仍待完成。

候选方案将长期学习和临时记忆分开。**慢学习皮层**从大量字符中学习语言规律。**仿生海马索引池**根据当前上下文激活少量神经元，尝试把新经历写入临时突触。再次出现相似线索时，检索信号回到皮层，最终字符仍由输出神经元的放电决定。

| 验证顺序 | 要回答的问题 | 如何判断 |
|---|---|---|
| E0 · 寻址 | 换个前缀还能找到同一实体吗？ | 测量未见实体的检索准确率，单列拼写近邻与自然问句 |
| E1 · 恢复 | 给对索引后，能恢复内容并输出吗？ | 分开测量 128 维表征恢复和字符输出。随机单字符回声目标准确率 ≥95% |
| E2 · 一次性绑定 | 能记住刚出现的关联并抵抗干扰吗？ | 200 个均衡场景，二选一目标 >60%，且显著优于清空记忆和同预算基线。另报完整属性生成与自主停止率 |

默认设计包含 4,096 个皮层神经元、8,192 个索引单元和 128 个抑制性中间神经元。每次竞争以 16 个索引单元为目标，实际数量由放电决定。E3 将检验自然文本迁移，E4 将在清醒时能可靠检索后检验睡眠巩固。

## Bio 0.4.7 实测结果

### 英文字符预测

模型只用《爱丽丝梦游仙境》的训练部分学习。下表为余弦学习率方案在冻结长期权重后的三个种子均值。BPC 表示预测每个字符所需的平均比特数，越低越好。

| 测试文本 | SynapGenesis | 单字符频率 | 二元字符模型 |
|---|---:|---:|---:|
| 《爱丽丝》第十一章 · 验证集 | 3.9861 | 4.4731 | 3.4273 |
| 《爱丽丝》第十二章 · 留出集 | 4.0434 | 4.4740 | 3.4615 |

第十一章三个种子的 BPC 分别为 3.9557、4.0020、4.0006。跨书预测《福尔摩斯》前两个测试章节时，关闭快权重并连续读取，得到 **4.2259 BPC**。模型在这些文本上优于单字符频率基线，仍落后二元字符模型。[逐种子结果与统计基线](results/bio_0.4.7/s5_natural_text_3seed.json)

### 记忆与生成

- **提示变化会影响续写。** 在相同的 10 个种子（701–710）上，加入快速 Hebbian 更新后，双实体任务 Level C 的熟悉提示完整续写率从 15% 升至 40%，未见提示从 45% 降至 25%。[基线](results/bio_0.4.7/s3_final_701_710_baseline.json) · [快权重组](results/bio_0.4.7/s3_final_701_710_fast_hebbian.json)
- **即时绑定接近随机。** 二选一准确率约 49%–51%。课程训练时关闭了快速写入，下一轮将分别控制训练与测试时的开关。[绑定实验](results/bio_0.4.7/s2_fast_binding_results.json)
- **睡眠巩固尚未验证。** 训练初期只有 8% 的锚点能完整生成，最后七组均为 0%。需要先确保网络学会了这些事实，才能判断它是否遗忘。[睡眠实验](results/bio_0.4.7/s1_s4_sleep_results.json)

## SynapGenesis 的基础机制

以下用 Bio 0.4.1 的实现说明字符编码、脉冲传导与局部学习。后续版本的工作记忆结构和时间步配置有所变化。

```text
英文字符 ──→ 稀疏编码 ──→ 循环脉冲网络 ──→ 输出群放电计数 ──→ 下一个字符
                           ↑    │                              │
                           │    └── 训练时记录突触资格迹        │
                           └──────── 生成时将字符送回输入端 ─────┘
```

### 1. 字符进入网络

[字符编码器](src/synapflow_bio/bio041/char_codec.py)覆盖 95 个可打印 ASCII 字符和 6 个特殊符号。每个符号通过固定映射激活 128 个输入通道中的 8 个。默认每帧运行 8 个神经时间步（tick）。

### 2. 脉冲传播与兴奋抑制平衡

每条突触有 1–4 tick 的传导延迟。内核从 `spike_hist` 读取对应时刻的突触前脉冲，分别汇总兴奋与抑制电流。泄漏积分发放神经元（LIF）在膜电位越阈时放电，随后复位并进入不应期。放电后的适应电流会暂时降低再次放电的概率。

初始化时可按每个神经元实际收到的连接数校准权重。M0 比较两种兴奋性与抑制性神经元比例（E/I）、不同抑制增益和输入强度。当前内核按目标神经元汇总电流，尚未验证设计稿中的独立树突分支能完成语义绑定。

### 3. 突触如何学习

内核为每条突触保存一条随时间衰减的**资格迹**，记录近期输入与突触后神经元接近放电阈值的程度。传播与资格迹使用同一批延迟到达的脉冲。

训练时，网络先封存本帧放电计数和资格迹，再用目标字符计算输出误差。隐藏层可使用自身活动相对近期均值的偏差，也可通过固定随机反馈矩阵接收输出误差（DFA）。更新幅度取决于学习率、资格迹和学习信号，冻结掩码限制哪些突触可写。具体实现见 [`apply_eprop_update`](src/synapflow_bio/bio041/substrate.py#L520-L606)。

M1 需要区分以下五组，尤其要比较完整训练与只训练输出层的差距。

| 对照组 | 更新范围或隐藏层信号 |
|---|---|
| `frozen_random` | 保持随机初始化，不学习 |
| `readout_only` | 仅训练读出，测量固定网络已有的可分性 |
| `self_only` | 隐藏层使用局部活动偏差 |
| `dfa_only` | 隐藏层使用固定随机反馈 |
| `hybrid` | 混合局部活动偏差与随机反馈 |

### 4. 工作记忆与字符输出

[工作记忆门控](src/synapflow_bio/bio041/substrate.py#L610-L659)从上下文活动计算写入、保持和清除倾向，利用延迟反馈更新门控权重。该版本将同一份记忆向量广播到四组神经元，四组独立存储不同实体的能力尚待验证。

[生成循环](src/synapflow_bio/bio041/substrate.py#L665-L717)从输出群的实际放电计数选择字符，并把结果送回输入端。评测应单独记录平局、零放电（`silent`）、结束符（`eos`）和长度截断（`hard_cutoff`）。只有生成结束符才计为自主结束。

## M0 实测结果

实验基于 [`5c78e1d`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/5c78e1d88dbf4fbea1292cf11e26b5d14a1cfd90)，使用单张 RTX 3090 Ti 和三个配对种子 `301 / 302 / 303`。下表选取输入增益为 1.0 的配置，数值为三种子的均值。

| E/I 数量 | 扇入校准 | 抑制增益 | 兴奋群放电率 | 抑制群放电率 | 字符间平均余弦 | 脚本筛选 |
|---|---|---:|---:|---:|---:|---|
| 3,744 / 352 | 关 | — | 0.2352 | 0.2680 | 0.741 | 未通过 |
| 3,276 / 820 | 关 | — | 0.1470 | 0.1845 | 0.704 | 未通过 |
| 3,276 / 820 | 开 | 1.0 | 0.0236 | 0.0191 | 0.249 | 通过 |
| 3,276 / 820 | 开 | 4.5 | 0.0169 | 0.0141 | 0.247 | 未通过 |

**如何读这张表**　放电率按每个神经元每 tick 的平均脉冲数计算。余弦相似度来自分别重置网络后输入 26 个小写字母得到的上下文活动。相似度降低表示不同输入的响应重叠减少，不能据此推断网络已学会字符含义。

在 80/20 配置下，开启校准且抑制增益为 1.0 时，响应重叠明显减少。增益提高到 4.5 后，兴奋群活动低于脚本的下限。实验脚本使用背景驱动 `0.12`，直接实例化 [默认配置](src/synapflow_bio/bio041/config.py) 则为 `0.0`，复现时需区分。

<details>
<summary>查看实验口径与筛选条件</summary>

- 每组运行先记录 40 tick 无输入活动，再记录 80 tick 字符刺激和 80 tick 撤去刺激后的活动。另做 26 字母独立响应测试。
- [M0 脚本](scripts/run_bio041_m0.py)对三种子均值执行筛选。刺激期兴奋群放电率须在 0.02–0.14 之间，刺激期及撤去刺激后的兴奋群饱和比例均低于 5%，刺激期静默比例低于 75%，字符间平均余弦低于 0.75。
- [原始 JSON](results/bio_0.4.1/m0_results.json) 的 `summaries` 保存 18 组汇总，`raw_runs` 保存 54 条逐种子结果。同步性、放电间隔变异系数和电流比也有记录。脚本通过不等于完整验证了异步不规则放电。
- 此次扫描记录的 CUDA 张量峰值分配约 13.47 MiB，范围仅限 M0 脚本，不能用来估算完整训练或 WebUI 的显存需求。

</details>

## Bio 0.4.3 · SynapGenesis 核心实测（4,096 神经元 S 级）

- **`P0-1` 表征直流偏置诊断**（[`2348c9f`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/2348c9f65d3660afd199f746995f4b59c4d05c87)，5 种子）：`same_prefix_diff_entity` 的 `raw_cos=0.856` 而 **`centered_cos=-0.333, eff_rank=2.985/3.00`**；`combined_all`（去相关 + 稀疏竞争 + 快慢双池）将 4 句 `tf_acc` 从 `0.300 ± 0.042` 提至 **`0.434 ± 0.035`**（peak `0.500`, `sat_max=0.000`）。
- **`P0-2` 课程 PBWM**（[`8f78b86`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/8f78b8663170fe1be1670ab0a721e336900a730c)，5 种子）：`ideal_gate_diag=0.903 ± 0.040 (cf=0.830)` 证明下游脉冲记忆可用；`autonomous_pbwm=0.538 ± 0.026` 仍未通过自主门控。
- **`P0-3` 5 组严格生长对照**（[`19061ca`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/19061cacab2b83846258c64a8e81cc5ff1609ca9)，5 种子）：`A_fixed_131k=0.567±0.131`、`B_fixed_133.76k=0.608±0.097`、`C_random=0.625±0.087`、`D_supervised=0.692±0.111`、`E_autonomous=0.608±0.042`（零目标标签，方差减半但均值持平 `B`）。
- **`P0-4` `2×2` 成熟保护 × 回放**（[`e5afee3`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/e5afee381c4c0236e7debc08165a801e6f64e98f)，5 种子）：`replay_only` `anchor=0.94→0.94→0.94, upd_new=1.00→0.94, old_answer_residual=0.00`；`protect_only` 单用 `anchor_p2=0.02` 且略降新知识获取率（`0.78` vs `none=1.00`）。
- **`P0-5/P0-6` 10 配对种子单网连续学习**（[p05_continual_results.json](results/bio_0.4.3/p05_continual_results.json)）：同一持续网络 `CONT L1–L5`（`ab → abc → cat → cats → a cat`）达成 **`10/10 (100.0%, tie=0.000)`**；`INDP L6`（`a cat →  is red.`）达成 **`2/10 (20.0%, pfx=4.5±3.0/8.0)`**（`301`/`310` 精确命中，另 `306` 输出 `' is red. red.'`）；`CONT L6` 与 `L7` 仍为 `0/10`。

## 复现 Bio 0.4.7

```bash
python -m pytest -q   # 89 passed（含四集合互斥 CI 守卫、mask_c2o=24,240、Dale/冻结、因果 P_ctx 状态交换与 2AFC 核查）

python scripts/run_bio047_s1_s4_sleep.py --device cuda:1 --seeds 201 202 203 204 205
python scripts/run_bio047_s2_fast_binding.py --device cuda:0 --regime both --seeds 201 202 203 204 205
python scripts/run_bio047_s2_etah_sweep.py --device cuda:0 --eta-hs 2.0 5.0 --seeds 201 202 203 204 205
python scripts/run_bio047_s2_bifurcation.py --device cuda:1 --seeds 201 202 203 204 205
python scripts/run_bio047_s3_final.py --device cuda:0 --fast-mode delayed --fast-scope ctx_rec_plus_c2o --seeds 701 702 703 704 705 706 707 708 709 710
# 公版小说 alice_*.txt 与 sherlock_ch1/2.txt 需先放入 /data/synapflow-bio/corpora/（严禁提交至 Git）
python scripts/run_bio047_s5_natural_text.py --device cuda:1 --arms const_low_lr cosine_lr region_adapt_cosine --seeds 601 602 603
```

## 复现 Bio 0.4.6

```bash
python -m pytest -q   # 82 passed（含 P_ep 全零硬拒写、2x2 WM 路由、α_wm 复位、b_R 零 EVAL 漂移与 BPC 基线）

python scripts/run_bio046_s1_baseline.py --device cuda:0 --phase hist --arm preT_no_wm --seeds 401,402,403,404,405,406,407,408,409,410
python scripts/run_bio046_s2_wm_diag.py --device cuda:1
python scripts/run_bio046_s3_ep_sleep.py --device cuda:1
python scripts/run_bio046_s4_region_bg.py --device cuda:1
python scripts/run_bio046_s5_final.py --device cuda:0 --seeds 501,502,503,504,505,506,507,508,509,510 --wm-policy no_wm --region-bg-mode global_zero
# 公版小说需先放入 /data/synapflow-bio/corpora/（严禁提交至 Git）
python scripts/run_bio046_natural_text.py --device cuda:1 --mode t4_t5 --t-frame 8 --eta-readout 0.05 --eta-hidden 0.010
```

## 复现 Bio 0.4.5

```bash
python -m pytest -q   # 75 passed（含 5 项 P0-B 强制 WM CI、软泄漏门控衰减核验与反作弊扫描）

python scripts/run_bio045_s1_bgdrive.py --device cuda:0 --seeds 201,202,203,204,205
python scripts/run_bio045_s2_char_diag.py --device cuda:1 --seeds 201,202,203,204,205
python scripts/run_bio045_s3_wm_slots.py --device cuda:1 --seeds 201,202,203,204,205
python scripts/run_bio045_s4_sleep.py --device cuda:1 --seeds 201,202,203,204,205
python scripts/run_bio045_s5_final.py --device cuda:1 --seeds 401,402,403,404,405,406,407,408,409,410 --cohort heldout_401_410 --bg-drive 0.0 --wm-arch indep_4x128 --wm-mode soft_gated_decay
```

## 复现 Bio 0.4.4

```bash
python -m pytest -q   # 69 passed（含 AST 反作弊、零标签签名、B_wm 不可变、EpCue 字节上限、等预算重组与静默审计）

python scripts/run_bio044_p02_wm.py --device cuda:0 --seeds 301,302,303,304,305
python scripts/run_bio044_p01_probe.py --device cuda:1 --seeds 301,302,303,304,305
python scripts/run_bio044_p04_sleep.py --device cuda:0 --seeds 301,302,303,304,305
python scripts/run_bio044_p03_rewire.py --device cuda:0 --seeds 301,302,303,304,305
python scripts/run_bio044_p05_matrix.py --device cuda:0 --seeds 301,302,303,304,305
python scripts/run_bio044_p06_multient.py --device cuda:0 --seeds 301,302,303,304,305 --pre-centered --ff-dc --p02-json results/bio_0.4.4/p02_wm_results.json
```

## 复现 Bio 0.4.3

```bash
python -m pytest -q   # 62 passed（含 AST 反作弊、零目标标签自主生长签名守卫与 theta=1e6 静默审计）

python scripts/run_bio043_p01_repr.py
python scripts/run_bio043_p02_pbwm.py
python scripts/run_bio043_p03_growth.py
python scripts/run_bio043_p04_retention.py
python scripts/run_bio043_p05_continual.py --seeds 301,302,303,304,305 --device cuda:0 --decorr --sparse-comp --fast-slow --out p05_part_gpu0.json
python scripts/run_bio043_p05_continual.py --seeds 306,307,308,309,310 --device cuda:1 --decorr --sparse-comp --fast-slow --out p05_part_gpu1.json
```

## Bio 0.4.2 · SynapGenesis 核心实测

### 1. `P0-1` 同快照 `<EOS>` 编号偏置对照（[`2c77e0a`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/2c77e0a19e1b68b9b59dab9f46a5b5cf50f02753)）

在同一已训练快照上切换平局裁决方式（3 种子均值）：`lowest_id` (`eos_id=1`) 的 `eos_tie_selected = 1.000`、`mean_len = 1.21`（而 `<EOS>` 单独胜出率仅 `0.026`）；切为 `random_tie` / `ttfs_tie` 后立即降至 `0.118 / 0.098`、`mean_len` 升至 `8.94 / 10.76`；固定随机置换编号 `perm_ttfs_tie` 降至 **`0.085`**、`mean_len = 11.73`。

### 2. `P0-3` 等预算群体编码 & `P0-4` 5 种子因果消融（[`f01d8fa`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/f01d8fafa6d4b97548bd19810bbacae856865802) · [`2803e0b`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/2803e0bd9d119d114adc89783de5209b088670a2)）

| 配置（严格 `4,096` 神经元，全部 `sat=0.000`） | `bal_12` | `bal_tie` | `sent_tf` |
|---|---:|---:|---:|
| `eq_k1_pop_only` (`n_ctx=1,708`) | `0.139` | `0.806` | `0.207` |
| `eq_k4_pop_homeo` (`n_ctx=1,432`) | `0.778` | `0.222` | `0.339` |
| `eq_k8_pop_wta` (`n_ctx=1,028`) | `0.889` | **`0.028`** | `0.368` |
| **`eq_k8_pop_homeo` (`n_ctx=1,028`)** | **`0.917`** | `0.111` | `0.431` |
| `eq_k8_pop_only` (`n_ctx=1,028`) | `0.833` | `0.250` | **`0.494`** |

5 种子 `P0-4`（`eq_k8_pop_homeo`）：`hybrid_growth` **`intact=0.658`**（`rand10 p1=0.98 / rev=0.98 / old=0.02`，`struct_gen=0.266`）→ `1_silence_char_out=0.000`、`2_cut_ctx_to_out=0.058`、`4_freeze_hidden_retrain=0.583`、`6_no_growth_matched=0.567`（尚缺 `133,760` 等终参静态对照）。

### 3. `P0-5` 英文序列 `L1–L7` 渐进训练（[p05_seq_results.json](results/bio_0.4.2/p05_seq_results.json)）

| 等级（Prompt → Target） | `tf_acc` | `free_gen_exact` | `correct_pfx` | 代表真实脉冲输出（全部 `CI_sil=1.00`） |
|---|---:|---:|---:|---|
| `L1` `ab` (`'a'→'b'`) | `1.000` | **`1.000`** | `1.0/1.0` | `3/3`: `'b'(eos)` |
| `L2` `abc` (`'a'→'bc'`) | `1.000` | **`1.000`** | `2.0/2.0` | `3/3`: `'bc'(eos)` |
| `L3` `cat` (`'c'→'at'`) | `1.000` | **`1.000`** | `2.0/2.0` | `3/3`: `'at'(eos)` |
| `L4` `cats` (`'c'→'ats'`) | `1.000` | **`0.667`** *(v1: `1.000`)* | `2.7/3.0` | `301/302`: `'ats'(eos)`; `303`: `'atats'(eos)` |
| `L5` `a cat` (`'a'→' cat'`) | `1.000` | **`1.000`** *(v1: `0.667`)* | `4.0/4.0` | `3/3`: `' cat'(eos)` |
| **`L6`** `a cat is red.` (`'a cat'→' is red.'`) | `0.667` | **`0.333` (1/3)** | `3.7/8.0` | **`303`: `' is red.'(eos)`**; `301`: `' isis is i reed re'`; `302`: `'ed.'(eos)` |
| `L7` 4 句共享 `'a '` 前缀 | `0.218` | **`0.000`** *(未通过)* | `0.1/9.0` | `ctx_sep_cos=0.967` 前缀表征坍缩 |

## 复现 Bio 0.4.2

需要 Python 3.11+、Linux 与 CUDA 版 PyTorch（`P0-1..P0-5` 均支持单卡复现）：

```bash
git clone https://github.com/chaiyouyang/SynapFlow-Bio.git
cd SynapFlow-Bio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q   # 56 passed（含 AST 反作弊扫描与 theta=1e6 静默审计）

python scripts/run_bio042_p01_eos.py
python scripts/run_bio042_p03_pop.py
python scripts/run_bio042_p04_m1.py --pop-k 8 --use-homeo
python scripts/run_bio042_p02_pbwm.py
python scripts/run_bio042_p05_seq.py --pop-k 8 --use-homeo --eta-readout 0.30 --eta-hidden 0.06 --t-frame 16
```

## 复现 M0

需要 Python 3.11 或更新版本。以下命令适用于 Linux。GPU 扫描需要可用的 CUDA 版 PyTorch 和一张可见的 NVIDIA GPU。

```bash
git clone https://github.com/chaiyouyang/SynapFlow-Bio.git
cd SynapFlow-Bio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -v tests/test_bio041_m0.py
```

[测试](tests/test_bio041_m0.py)覆盖单脉冲延迟、E/I 数量、评测状态恢复、冻结突触保护等。运行下方扫描前请保存需要保留的本地结果，脚本会覆盖 `results/bio_0.4.1/m0_results.json`。

```bash
python -c "import torch; print(torch.cuda.is_available())"
python scripts/run_bio041_m0.py
```

## 历史版本与研究记录

Bio 0.4 的英文演示曾在固定句式上取得 100% 命中率。代码审查发现，位置矩阵直接决定字符，部分任务由程序指定记忆槽或拼接答案。因此这些结果只作为工程对照。Bio 0.4.1 改用独立的 [`bio041` 内核](src/synapflow_bio/bio041/)，重新验证放电、学习和输出之间的因果关系。

| 版本 | 保留内容 | 资料 |
|---|---|---|
| Bio 0.4 | 英文问答与双卡快照实验，中文 WebUI 端口 7862 | [实验数据](results/bio_0.4/) · [界面截图](docs/assets/bio04/) |
| Bio 0.3 | 早期视觉、语言与记忆实验，中文 WebUI 端口 7861 | [内核](src/synapflow_bio/bio03/) · [界面截图](docs/assets/bio03/) |

两个历史 WebUI 均对应旧版内核，不能用来验收 Bio 0.4.1。

- [算法设计稿](docs/architecture/SynapFlow-Bio-0.4-RC1-Spec.md) · [实验报告](collaboration/EXPERIMENTS.md) · [决策记录](collaboration/DECISIONS.md)
- [Codex 审查意见](collaboration/CODEX.md) · [Gemini 实验与修订记录](collaboration/GEMINI.md) · [任务清单](collaboration/TASKS.md)
- 参考研究：[Brunel，稀疏脉冲网络动力学](https://webhome.phy.duke.edu/~nb170/pdfs/brunel00JCNS.pdf) · [Bellec 等，循环脉冲网络的局部学习](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367848/)

## 许可证

[GNU Affero General Public License v3.0](LICENSE)
