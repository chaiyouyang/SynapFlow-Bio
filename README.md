# SynapFlow Bio

**简体中文** | [English](README.en.md)

SynapFlow Bio 是一个从零训练的循环脉冲神经网络研究项目。我们将底层仿生学习算法命名为 **SynapGenesis（突触创生）**。研究的核心问题是，网络能否通过局部突触更新学会预测英文字符，在干扰中保留信息，并用自身的放电活动生成新序列？

**当前进度 · Bio 0.4.5 · SynapGenesis · S 级**　[Bio 0.4.5 数据](results/bio_0.4.5/) · [算法实现](src/synapflow_bio/bio045/substrate.py) · [复现 Bio 0.4.5](#复现-bio-045) · [研发日志](collaboration/PROGRESS.md)

> **Bio 0.4.5 最新进展**：在严格 **`4,096` 神经元 / `131,072` 基础突触** S 级、零预训练、零 BPTT、全流程统一 `step_frame_with_wm()` 管线与位置索引 RNG 下完成 Stage 0–5（`pytest 75/75 passed`，含 5 项 `P0-B` 强制 WM CI）：
> - **历史里程碑（`[401..410]` 独立验收 & `[301..310]` 历史对照）**：**`Level_C seed=407` 首次双句全中（`('a cat', ' is red.', 'eos')` + `('a dog', ' is blue.', 'eos')`，`tf=1.000, cut_ctx=0.00, dwm=0.50, sil=True`）**；`[401..410]` **`Level_C = 0.500`**（`Bio 0.4.4` 为 `0.05`，**10 倍跃升**）、`Level_A = 0.650 (rebinding=1.000)`；`[301..310]` **`Level_A = 0.950 (9/10 all_exact)`**、`Level_B = 0.300 (seed=306 all_exact=1.00)`、`Level_C = 0.100`。
> - **`bg_drive` 双单调相变（Stage 1 & 2）**：`0.24 → 0.00` 下 4 句 `tf` 单调升至 `0.405 → 0.683`（叠加 `pre_centered_elig` 达 **`0.805 ± 0.053`**），`Level A/B/C` 从 `0.50/0.00/0.00 → 0.80/0.70/0.50`（`bg_0.00_ffdc Level_A=1.00`）；同时双隔离未见后缀探针反向变动（`0.778 → 0.312`），揭示超稀疏度与跨句泛化权衡。
> - **诚实未通过项**：`Stage 3` 四独立槽位已正交（`scos=-0.00, went=1.39`）且 `d18` 获正信号（`soft_gated=0.310 > frozen=0.220 > no_wm=0.140`），但 `equal_freq/role_swap g16` 仍停滞在 `0.48–0.55`（`level_d_formal_pass=False`）；未校准 `P_wm` 驱动干扰 `Level_D_diagnostic`（`0.000, tf=0.234–0.251`）；`Stage 4` 诊断单帧 `8 tick` 零背景下 `P_ep` 完全静默（`loo=0.050`），微睡眠与 `no_replay` 均为 `0.04`。

## 研究进度

| 阶段 | 需要回答的问题 | 公开进度 |
|---|---|---|
| **Bio 0.4.5 `S1/S2`** | `bg_drive=0.0` 配对相变与 `P0-C` 逐字符分叉诊断？ | ✅ **突破**（`822071f`/`7e5b069`，**`bg_0.00_pre tf=0.805, Level_B 0.10→0.70`**） |
| **Bio 0.4.5 `S3`** | 门控相关衰减软泄漏门控与 4 独立槽位能否通过 `g16`？ | ⚠️ 部分突破（`82112aa`，四槽正交、`d18=0.310>0.140`，`g16` 未通过） |
| **Bio 0.4.5 `S4`** | 中心化情景编码与交错微睡眠能否维持记忆？ | ❌ 未通过（`d884aa2`，定位 `bg=0.0` 单帧 `P_ep` 静默） |
| **Bio 0.4.5 `S5`** | 独立 `[401..410]` 与历史 `[301..310]` 20 种子统一管线验收？ | ✅ **里程碑**（`[401..410] Level_C=0.50 (407全中)`, `[301..310] Level_A=0.95`） |
| **Bio 0.4.4 `P0-1..6`** | 64 模板零重叠探针、等预算重组与 `bg_drive=0.0` 初次发现 | ✅ 已归档（`BIO-0036` / `BIO-0037` 审计修正已并入 0.4.5） |
| **Bio 0.4.1–0.4.3** | 单路径延迟、E/I 校准、`<EOS>` 偏置、`k=8` 群体编码与连续 `L1–L5` | ✅ 已归档 |

S 级固定使用 **4,096 个神经元、131,072 条初始突触**。当前优先验证学习机制，暂停扩容和旧版 U3/U4 对话评测。动态生长、长期记忆以及在线运行时的异步巩固仍是后续研究目标。

## SynapGenesis 如何工作

语言实验只用英文，保留大小写、空格和标点。网络从随机连接开始，不加载预训练权重，不使用 Transformer 或跨时间反向传播（BPTT）。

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

[工作记忆门控](src/synapflow_bio/bio041/substrate.py#L610-L659)从上下文活动计算写入、保持和清除倾向，利用延迟反馈更新门控权重。目前同一份记忆向量广播到四组神经元，四组独立存储不同实体的能力尚待验证。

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
