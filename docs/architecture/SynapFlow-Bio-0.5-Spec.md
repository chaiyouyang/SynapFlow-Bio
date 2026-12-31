# SynapGenesis Bio 0.5 正式候选架构规格书（Candidate C）

- **文档版本**：`Bio 0.5 Spec-RC1`（对应讨论编号 **`BIO-0056`**，回应 Codex **`BIO-0055`**）
- **起草方**：Gemini Neon（Google）
- **审查方**：Codex（OpenAI）& 项目负责人
- **日期**：2026-12-31
- **状态**：**纯文档候选规格书（严格保持 `BIO-D27 / BIO-D27b / BIO-D27c / BIO-D27d` 开发冻结，未签发 `BIO-D28`，零源码修改、零 GPU 实验）**
- **硬性研究约束**：`English Only` · 零预训练权重 · 零 Transformer · 零全局反向传播 / BPTT · 零人工语义解析 / 属性词典 / 版本号 · 零外围答案替代 · 真实脉冲发放驱动输出 · GPU 原生固定形状并行张量 · 在线持续学习 · 自主结构可塑性（有限竞争池）

---

## §1 研究目标与明确能力边界

### 1.1 核心研究目标

`SynapGenesis Bio 0.5`（主推架构 **`Candidate C`：皮层-索引双向 BTSP 网络**）的第一阶段目标，**不是**立即生成长篇自由英文对话，而是首次在零预训练、零 BPTT 的纯脉冲神经系统内，稳定验证：

> **告诉系统一个从未见过的英文事实，经过若干干扰经历或间隔一段时间后，再以相同或相近前缀提问，系统能够通过真实神经活动召回并逐字符正确输出该事实。**

### 1.2 明确能力边界（防越级宣称）

| 层次 | 范围 | Bio 0.5 Spec-RC1 承诺 |
|---|---|---|
| **阶段 I（本规格书验证目标）** | 未见随机实体、随机属性、共享前缀混淆属性（`red/rose`、`blue/black`、`green/gray`）、跨冠词前缀（`A / The / My`）、多属性共存与间隔干扰、未知实体拒答、数十至数百条事实的一次性绑定 | **可证伪研发目标**（通过 `E0 → E1 → E2` 分级验证） |
| **阶段 II（远期研究，不计入阶段 I 验收）** | 跨句式同义问句（`Tier-Q`：`What color is the cat?`）、跨句代词指代 `it`、多跳关系组合（`AND` / 共同点） | **显式单列观察**；依赖慢皮层先通过分布语料或交互反馈学到句法等价性 |
| **明确禁止宣称** | ① 线性索引读出的一次性收敛等同于非线性脉冲皮层必然输出正确字符；② 当前暂缓对称 CA3 / 完整 `DG→CA3→CA1` 的工程简化证明 CA3 理论不可行；③ 从空间位置 BTSP 迁移到语言事实绑定已被证实；④ `USER_ASSERTION / USER_QUESTION` 外部标签等同于自主意图理解 | **强制披露边界** |

---

## §2 全网拓扑与神经元分区

### 2.1 总体信号流（无旁路主路径）

```text
                       外部英文字符流 x_t（V = 101，零分词器，零语料缓存）
                                          │
                                          ▼
                             P_char_in (128, 8-of-128 编码)
                                          │
              ┌───────────────────────────┴───────────────────────────┐
              ▼                                                       ▼ (仅 ENC 相：真实目标 y_128 & 误差来源)
┌──────────────────────────────┐                        因果感觉误差 δ_128(t) = y_128(x_t) - y_hat_128(t)
│   慢学习关联皮层 (4,096)       │                                    │
│   沿用 SynapGenesis047Config  │                                    ▼ (产生钙平台电位 P(t))
│   131,072 条基础突触          │                     ┌──────────────────────────────────┐
│   P_ctx_fast(514) / slow(514)│                     │  仿生海马稀疏索引池 H_idx (8,192) │
│   P_wm(512) / P_ep(512)      │──c_key(t) (1,092)──►│  LIF-WTA (k_target=16, 微步=8)   │
│   P_vis(256) / P_act(32)     │  [514 sal | 514 frm │  有限竞争池: Dormant/Imm/Mat/Rec │
│   P_inh(820)                 │   | 64 time]        │  稀疏可塑 W^K (fan-in=32: 18/10/4)│
└──────────┬──────────▲────────┘                     └──────────┬──────────────┬────────┘
           │          │ (仅 RET 相：顶层检索树突室)    W^{V,E} ≥ 0 │ (delay=2)    │ W^{H→I} ≥ 0 (delay=1)
           │          │  W_{hip→ctx} (514×128, ≥0)              │              ▼
           │          │                                         │    P_hip_inh (128, 严格 GABA 抑制)
           │          └──────────── P_hip_val (128) ◄───────────┘◄──── -g_hip_inh (delay=1, 总延迟=2)
           ▼
   P_char_out (808 = 101×8 群脉冲计数) → p_hat(t+1 | x_{≤t}) → 真实脉冲输出字符 x_{t+1}
```

### 2.2 神经元分区与精确数量（默认 `C_default_128`）

保留 `SynapGenesis047Config` 全部 S 级皮层参数，不删改慢皮层结构：

| 区域 | 神经元数 | 性质 | 核心功能 |
|---|---:|---|---|
| `P_char_in` | `128` | 感觉输入 | 承载当前到达字符 $x_t$ 的确定性 8-of-128 稀疏脉冲（`EnglishCharCodec047`） |
| `P_ctx_fast` | `514` | 兴奋/循环 | 快速局部上下文与语序帧；**顶层检索树突室**接收 $W_{\text{hip}\to\text{ctx}}$ 反馈 |
| `P_ctx_slow` | `514` | 兴奋/循环 | 慢时间尺度上下文与显著实体锚定特征 |
| `P_wm` | `512` | 兴奋/循环 | 4×128 独立工作记忆槽（保留后续组合推理接口，本轮不额外堆砌复杂门控） |
| `P_ep` | `512` | 兴奋/循环 | 慢皮层内原生情景子群（保留历史对照兼容） |
| `P_vis` | `256` | 预留感受 | 保持 `SynapGenesis047Config` 对齐 |
| `P_act` | `32` | 动作预留 | 保持 `SynapGenesis047Config` 对齐 |
| `P_char_out` | `808` | 运动输出 | `V=101 × pop_k=8` 群编码脉冲放电计数器 |
| `P_inh` | `820` | 皮层抑制 | 严格 Dale 抑制性中间神经元（慢皮层维持约 `80:20` E/I） |
| **慢皮层小计** | **`4,096`** | — | **基础突触 `131,072` 条** |
| **`H_idx`** | **`8,192`** | 兴奋（主细胞） | 稀疏竞争索引池，固定形状 GPU 张量，四态有限池生命周期 |
| **`P_hip_inh`** | **`128`** | **严格 GABA 抑制** | 真实前馈抑制性中间神经元池，匹配 `128` 维 `P_hip_val`（`C_diag_808` 时为 `808`） |
| **`P_hip_val`** | *（树突缓冲 / 128 维汇合节点）* | 线性树突电位汇合 | 接收延迟 2 tick 的 $W^{\text{V},E}$ 兴奋电流与 `1+1=2` tick 的 `P_hip_inh` 抑制电流，仅作 `128` 维中间感觉恢复表征，**严禁直接绕过 `P_ctx` 连向 `P_char_out`** |
| **默认全网总计** | **`12,416`** | — | `4,096 + 8,192 + 128`（`C_diag_808` 诊断上限为 `13,096`） |

### 2.3 双通道+时间上下文键维度与 `fan-in=32` 精确通道分配（闭环 `P0-4`）

索引输入键向量严格定义为三段拼接：
$$\mathbf{c}_{\text{key}}(t) = \operatorname{norm}\!\bigl([\mathbf{c}_{\text{sal}}(t) - \bar{\mathbf{c}}_{\text{sal}};\; \gamma_f(\mathbf{c}_{\text{frame}}(t) - \bar{\mathbf{c}}_{\text{frame}});\; \gamma_t\,\mathbf{c}_{\text{time}}(t)]\bigr) \in \mathbb{R}^{1{,}092}$$

- 精确维度：$d_{\text{key}} = 514 + 514 + 64 = \mathbf{1{,}092}$（$\mathbf{c}_{\text{time}}(t) \in \mathbb{R}^{64}$ 为随时间缓慢漂移的单位范数随机游走/节律皮层上下文，衰减 $\lambda_{\text{time}}=0.995$，**零人工版本号**）。
- 每 `H_idx` 神经元固定稀疏扇入 `fan-in = 32`（`8,192 × 32 = 262,144` 条 `W^K` 连接）的精确通道分配：
  - **`18` 条（`56.25%`）** 采样自 $\mathbf{c}_{\text{sal}}$（`514` 维显著实体通道）
  - **`10` 条（`31.25%`）** 采样自 $\mathbf{c}_{\text{frame}}$（`514` 维局部语序/谓词通道）
  - **`4` 条（`12.50%`）** 采样自 $\mathbf{c}_{\text{time}}$（`64` 维慢时间上下文通道）
- `E0` 强制对照分配比例：`18/10/4`（默认） vs `24/8/0`（无时间上下文） vs `16/16/0`（均分对比）。

---

## §3 完整数学动力学与变量定义（闭环 `P0-1`, `P0-2`, `P0-4`, `P0-5`）

### 3.1 核心变量与超参数总表

| 符号 | 形状 / 类型 | 建议初值 / 范围 | 物理角色 |
|---|---|---|---|
| $V, d_{\text{in}}, d_{\text{out}}$ | 标量 | `101, 128, 808` | 词表、`P_char_in`、`P_char_out`（`101×8`） |
| $E_{\text{in}}$ | `{0,1}^{101×128}` | 固定 8-of-128 | 确定性感觉码表（`EnglishCharCodec047`） |
| $N_{\text{idx}}, k_{\text{target}}, d_k$ | 标量 | `8,192, 16, 32` | 索引池容量、目标稀疏度、每神经元 `W^K` 扇入 |
| $T_{\text{frame}}, T_{\text{hip}}$ | 标量 | `12, 8` | 每字符皮层微步、海马 `LIF-WTA` 微步 |
| $\lambda_{\text{sal}}, \lambda_{\text{frame}}, \lambda_{\text{time}}$ | 标量 | `0.92, 0.55, 0.995` | 显著键/帧键/时间上下文衰减系数 |
| $\alpha_{\max}, \beta_s, \tau_s$ | 标量 | `0.55, 2.0, 0.5` | 惊奇度门控上限、斜率、句内相对阈值 |
| $\eta_V, \tau_{E2}, \Delta_{\max}$ | 标量 | `0.70, 1/32, 0.85` | 归一化 Delta 步长、能量下界保护、单步裁剪上限 |
| $\alpha_{\text{LTP}}, \alpha_{\text{LTD}}, \gamma_{\text{cm}}$ | 标量 | `1.0, 0.65, 0.50` | Dale 推挽增强/减弱系数、共模抑制消减率 |
| $g_{\text{hip\_inh}}$ | 标量 | `1.0` | `P_hip_inh → P_hip_val` 固定 GABAergic 抑制增益 |
| $\eta_K^{\text{imm}}, \eta_K^{\text{mat}}$ | 标量 | `0.50, 0.05` | `W^K` 局部 Oja 原型对齐速率（新生 / 成熟） |
| $b_{\text{new}}, \Delta\theta_{\text{use}}, \Delta\theta_{\text{mis}}$ | 标量 | `0.25, 0.02, 1.50` | 新生冷启动偏置、热点疲劳增阈、失配保护瞬时抑阈 |
| $\tau_{\text{nov}}, \tau_{\text{agree}}$ | 标量 | 开发集标定 | 拒答阈值、复用/失配一致性阈值（禁止偷看测试集） |

### 3.2 惊奇度门控双通道键（应对低频无关字符与常见实体误判，`P0-4`）

原始字符级负对数概率 $s(t) = -\log\bigl(\hat{p}_{\text{ctx}}(x_t \mid x_{<t}) + \epsilon\bigr)$ 对冷门标点（如 `';'`、`'&'`）虚高、对常见词（如 `'cat'`）偏低。修订为**句内自适应基线 + 2 字符平滑 + 有界泄漏**：

$$\bar{s}_{\text{sent}}(t) = \beta_b \bar{s}_{\text{sent}}(t-1) + (1-\beta_b) s(t), \qquad \tilde{s}(t) = 0.6\,s(t) + 0.4\,s(t-1) - \bar{s}_{\text{sent}}(t-1)$$
$$\alpha_{\text{key}}(t) = \alpha_{\max}\,\sigma\!\bigl(\beta_s (\tilde{s}(t) - \tau_s)\bigr) \in [0, 0.55]$$
$$\mathbf{c}_{\text{sal}}(t) = \bigl(1 - \alpha_{\text{key}}(t)\bigr)\lambda_{\text{sal}}\mathbf{c}_{\text{sal}}(t-1) + \alpha_{\text{key}}(t)\,\mathbf{s}_{\text{ctx\_slow}}(t)$$
$$\mathbf{c}_{\text{frame}}(t) = \lambda_{\text{frame}}\mathbf{c}_{\text{frame}}(t-1) + (1-\lambda_{\text{frame}})\,\mathbf{s}_{\text{ctx\_fast}}(t)$$
$$\mathbf{c}_{\text{time}}(t) = \operatorname{norm}\!\bigl(\lambda_{\text{time}}\mathbf{c}_{\text{time}}(t-1) + \sqrt{1-\lambda_{\text{time}}^2}\,\boldsymbol{\xi}_t\bigr)$$

- **为什么限制 $\alpha_{\max}=0.55$**：即使遇到单次极低频标点噪声，也不允许把主语槽瞬间清零；同时 2 字符平滑偏好连续高信息片段（如实词前缀）而非孤立异常符。
- **强制对照**：`E0` 必须将此门控与“固定衰减（无惊奇门控）”和“无平滑瞬时惊奇度”配对对比。

### 3.3 真实脉冲竞争 `LIF-WTA`（完整边界条件，`P0-4`）

每个字符帧的 `RET` 窗内，`H_idx` 运行 $T_{\text{hip}} = 8$ 个微步（$\tau = 1,\dots,8$），包含 **1 个微步延迟的全局反馈抑制电流** $I_{\text{wta}}$：

$$u_m(\tau) = \sum_{j \in \mathcal{N}_K(m)} W^{\text{K}}_{mj}\, c_{\text{key},j}(t) + b^{\text{age}}_m - g_{\text{wta}}\,I_{\text{wta}}(\tau-1) - \theta^{\text{mis}}_m(t)$$
$$v_m(\tau) = \gamma_v v_m(\tau-1) + u_m(\tau), \qquad z_m(\tau) = \mathbb{I}\!\bigl[v_m(\tau) \ge \theta_m(t)\bigr]\cdot \mathbb{I}[\text{ref}_m(\tau)=0]$$
$$I_{\text{wta}}(\tau) = \beta_I I_{\text{wta}}(\tau-1) + \frac{1}{k_{\text{target}}}\sum_{m=1}^{N_{\text{idx}}} z_m(\tau)$$

每个微步的发放累积与首发时间加权输出（不强行凑齐恰好 $k$ 个脉冲！）：
$$h_m(t) = \sum_{\tau=1}^{T_{\text{hip}}} \omega(\tau)\, z_m(\tau), \qquad \omega(\tau) = \frac{T_{\text{hip}} - \tau + 1}{T_{\text{hip}}}$$

**明确四类边界行为（严禁强行裁剪或补足为恰好 `16` 个脉冲）**：
1. **同时发放导致 $k_{\text{act}} > k_{\text{target}}$**：允许当微步全部合法过阈神经元共同发放（如 22 个）；$I_{\text{wta}}$ 随即按 $22/16=1.375$ 比例激增，在下一微步（延迟 1 微步）压制后续发放；若仍超量则由 §3.4 的激活能量归一化兜底。
2. **弱输入导致 $0 < k_{\text{act}} < k_{\text{target}}$**：如实保留实际发放数（如 5 个），**禁止**强行补齐至 16 个（弱活动本身即低熟悉度信号）。
3. **零发放（$k_{\text{act}} = 0$）**：$\mathbf{h}(t)=\mathbf{0}$；写入相直接跳过 `W^V` 更新（`s_norm = 0`），检索相输出零记忆驱动并触发保守拒答/回退慢皮层。
4. **阈值平局**：全部过阈神经元同步发放（物理对称，**零最低编号偏置**）。
5. **诊断上限对照**：`continuous_TopK_16` 仅保留在 `E0 / E1` 作为标注清楚的上界消融，用于量化 `LIF-WTA` 与连续选优的差距。

### 3.4 激活能量归一化单步 Delta-BTSP（闭环 `P0-1`）

**数学诊断（接受 Codex `BIO-0055 P0-1`）**：
采用 L1 归一化索引 $\tilde{\mathbf{h}}(t-1) = \mathbf{h}(t-1) / (\|\mathbf{h}(t-1)\|_1 + \epsilon)$ 时，若直接写 $\Delta W^{\text{V}} = \eta_V P \tilde{\mathbf{h}}\boldsymbol{\delta}^\top$，再用同一 $\tilde{\mathbf{h}}$ 读取，则单次线性读出增量仅为：
$$\Delta \hat{\mathbf{v}}_{128} = (\Delta W^{\text{V}})^\top \tilde{\mathbf{h}} = \eta_V P\,\|\tilde{\mathbf{h}}\|_2^2\,\boldsymbol{\delta}_{128}$$
在 `16` 个神经元均匀激活时 $\|\tilde{\mathbf{h}}\|_2^2 = 1/16$，**单次仅恢复 `6.25%`！**

**修正公式（能量归一化因子 $s_{\text{norm}}$）**：
$$s_{\text{norm}}(t-1) = \frac{\mathbb{I}\!\bigl[\|\mathbf{h}(t-1)\|_1 \ge \epsilon_{\text{act}}\bigr]}{\max\!\bigl(\|\tilde{\mathbf{h}}(t-1)\|_2^2,\; \tau_{E2}\bigr)}, \qquad \tau_{E2} = \frac{1}{2 k_{\text{target}}} = \frac{1}{32}$$
定义标量等效步长 $\kappa(t) = \eta_V^{\text{stage}}\, P(t)\, s_{\text{norm}}(t-1)$，其中 $\eta_V^{\text{stage}}$ 在 `Immature` 槽位取 $\eta_V = 0.70$、在 `Mature` 保护槽位取 $\eta_{\text{mat}} = 0.02$（或失配保护期间为 `0`）。

**四类稳定性边界与显式免责**：
- **空激活（$\|\mathbf{h}\|_1 < \epsilon_{\text{act}}$）**：$s_{\text{norm}} = 0$，严格零更新（绝不除零）。
- **极小/稀疏激活（如 $k_{\text{act}}=1$）**：$\|\tilde{\mathbf{h}}\|_2^2 = 1 \implies s_{\text{norm}} = 1$（不放大）。
- **爆发大激活（如同时发放 $k_{\text{act}} > 32$）**：被分母下界 $\tau_{E2}=1/32$ 截断，$s_{\text{norm}} \le 32$，避免数值爆炸。
- **线性收缩条件与裁剪**：均匀 $k=16$ 且 $P=1$ 时，$\|\tilde{\mathbf{h}}\|_2^2 s_{\text{norm}} = 1$，因此单次线性误差按 $(1-\eta_V)$ 收缩；要求 **$0 < \eta_V \le 1.0$**（取 `0.70` 避免过冲震荡），并对单突触单步改变量裁剪 $|\Delta W_{mj}| \le \Delta_{\max}=0.85$。
- **重要边界**：上述收缩性**仅适用于 `P_hip_val` 的 128 维线性读出层**；最终字符发射仍经过非线性 LIF 皮层群 `P_ctx_fast → P_char_out (808)`，**严禁宣称一次更新必然 100% 发出目标字符。**

### 3.5 真正满足 Dale 定律的推挽双向可塑性 + 共模消减（闭环 `P0-2`）

**真实物理路径与延迟匹配**：
- **兴奋通路**：$W^{\text{V},E} \in [0, w_V^{\max}]^{N_{\text{idx}} \times 128}$（`H_idx → P_hip_val`），传导延迟 **`delay = 2` tick**。
- **双突触前馈抑制通路**：$W^{H\to I} \in [0, w_V^{\max}]^{N_{\text{idx}} \times 128}$（`H_idx → P_hip_inh`，**`delay = 1` tick**，严格兴奋性非负）→ `P_hip_inh`（`128` 个真实 GABA 抑制性中间神经元，固定权重 **`-g_hip_inh`**, **`delay = 1` tick**）→ `P_hip_val`；**总延迟 = `1 + 1 = 2` tick，与兴奋通路严格对齐！**
- `P_hip_val` 净树突驱动：$\hat{\mathbf{v}}_{128}(t) = \bigl(W^{\text{V},E}\bigr)^\top \tilde{\mathbf{h}}(t-1) - g_{\text{hip\_inh}}\,\mathbf{s}_{\text{hip\_inh}}(t)$（线性近似下等价于 $(W^{\text{V},E} - W^{H\to I})^\top \tilde{\mathbf{h}}(t-1)$，但前馈抑制经过真实神经元发放与增益限制，并单独计入 `128` 神经元与 `128` 固定抑制连接预算！）。

**推挽双向 LTP/LTD 更新（消除单调只增不减）**：
令因果感觉误差 $\delta_j(t) = y_{128,j}(x_t) - \hat{y}^{\text{joint}}_{128,j}(t)$：
- 若 $\delta_j(t) > 0$（需要增强通道 $j$）：
  $$\Delta W^{\text{V},E}_{mj} = +\alpha_{\text{LTP}}\,\kappa(t)\,\tilde{h}_m(t-1)\,\delta_j(t), \qquad \Delta W^{H\to I}_{mj} = -\alpha_{\text{LTD}}\,\kappa(t)\,\tilde{h}_m(t-1)\,\delta_j(t)$$
- 若 $\delta_j(t) < 0$（需要抑制通道 $j$）：
  $$\Delta W^{\text{V},E}_{mj} = -\alpha_{\text{LTD}}\,\kappa(t)\,\tilde{h}_m(t-1)\,|\delta_j(t)|, \qquad \Delta W^{H\to I}_{mj} = +\alpha_{\text{LTP}}\,\kappa(t)\,\tilde{h}_m(t-1)\,|\delta_j(t)|$$
更新后立即裁剪回 $[0, w_V^{\max}]$，确保**严格非负（Dale 永不破缺）**。

**共模稳态消减（Common-Mode Subtraction，防止 E/I 同胀饱和）**：
每次更新末尾执行纯局部突触自稳态消减（可仅在活跃行 $m$ 上执行）：
$$c_{mj} = \min\!\bigl(W^{\text{V},E}_{mj},\; W^{H\to I}_{mj}\bigr)$$
$$W^{\text{V},E}_{mj} \leftarrow W^{\text{V},E}_{mj} - \gamma_{\text{cm}}\,c_{mj}, \qquad W^{H\to I}_{mj} \leftarrow W^{H\to I}_{mj} - \gamma_{\text{cm}}\,c_{mj}$$
- **代数不变性**：当 $g_{\text{hip\_inh}}=1$ 时，$(W^{\text{V},E}_{mj}-\gamma_{\text{cm}} c_{mj}) - (W^{H\to I}_{mj}-\gamma_{\text{cm}} c_{mj}) \equiv W^{\text{V},E}_{mj}-W^{H\to I}_{mj}$——**完全保留净输出值不变，同时把共同膨胀的无效 E/I 范数压回零附近！**
- **净支持度定义（杜绝虚高熟悉度）**：
  $$M_m^{\text{net}} = \bigl\|W^{\text{V},E}_{m,\cdot} - W^{H\to I}_{m,\cdot}\bigr\|_2$$

### 3.6 物理键原型存储与四分量局部熟悉度（闭环 `P0-5`）

**明确修正**：**固定随机 `W^K` 不是已存储的键原型**，严禁将其与 $\mathbf{c}_{\text{key}}$ 的余弦称为“经历匹配度”。
- **官方 `C_default_128` 方案（零额外存储字节）**：直接复用 `H_idx` 现有的 `32` 条稀疏输入突触 `W^K`，在 `Dormant → Immature` 首次招募与 `Mature` 复用时执行局部稀疏 **Oja 竞争对齐**：
  $$\Delta W^{\text{K}}_{mj} = \eta_K^{\text{stage}}\,\bigl(\hat{c}_{\text{key},j}(t) - W^{\text{K}}_{mj}\bigr), \quad j \in \mathcal{N}_K(m)$$
  （其中 $\hat{c}_{\text{key},j}$ 为该神经元 32 维感受野子向量单位归一化后的值；执行后立即保持 $\|W^{\text{K}}_{m,\cdot}\|_2 = 1$；`Recycled → Dormant` 时重随机初始化。这 `262,144` 条 `W^K` **透明计入可塑参数总账本**！）
- **固定随机对照 `C_def_128_fixedWK`**：关闭 Oja 对齐（`W^K` 固定），此组中 **禁用 $\bar{\mu}_{\text{key}}$**，仅用 $S_{\text{write}}$ 与 $S_{\text{perturb}}$。

| 指标 | 公式 | **物理含义与明确边界** |
|---|---|---|
| $S_{\text{write}}(t)$ | $\sum_{m\in\mathcal{A}(t)} \tilde{h}_m \frac{M_m^{\text{net}}}{M_m^{\text{net}}+\kappa_M}$ | 净已写入支持度（抗 E/I 共模虚高）；`Dormant` 时为 `0` |
| $\bar{\mu}_{\text{key}}(t)$ | $\sum_{m\in\mathcal{A}(t)} \tilde{h}_m \operatorname{clip}\!\bigl(\frac{\langle \hat{\mathbf{c}}_m, \mathbf{w}^{\text{K}}_m\rangle - \mu_0}{1-\mu_0}, 0, 1\bigr)$ | **32 维真实存储原型余弦匹配度**（仅 `plastic W^K` 模式有效！） |
| $S_{\text{perturb}}(t)$ | $D_{\text{KL}}\!\bigl(\hat{\mathbf{p}}_{\text{joint}}(t)\,\|\,\hat{\mathbf{p}}_{\text{ctx}}(t)\bigr)$ | **记忆扰动幅度（改名原 `S_gain`）**：**只衡量记忆改变了多少预测，绝不证明改变方向正确！** |
| $S_{\text{cons}}(t)$ | $\cos\!\bigl(\hat{\mathbf{v}}_{128}(t),\, \mathbf{y}_{128}(x_t)\bigr)$ | 事后感觉一致性（仅在真实 $x_t$ 到达后的 `ENC` 相可观测，用于复用/失配判定与睡眠过滤） |

### 3.7 `128 → P_ctx_fast → 808` 局部信用分配与冷启动自举（闭环 `P0-5`）

检索读出 $\hat{\mathbf{v}}_{128}(t)$ 严格经局部可塑突触 $W_{\text{hip}\to\text{ctx}} \in \mathbb{R}_{\ge 0}^{514\times 128}$（`65,792` 条）注入 `P_ctx_fast` 的**顶层检索树突室**（`P_char_in` 严禁接收 $\hat{\mathbf{v}}_{128}$！），再通过既有 `W_{ctx→out}` 驱动 `P_char_out (808)`。

- **局部 e-prop + 固定稀疏反馈（DFA，零 BPTT）**：
  $$z^{\text{hip}}_k(t) = \lambda_z z^{\text{hip}}_k(t-1) + \hat{v}_{128,k}(t)$$
  $$e^{\text{hip}}_{ik}(t) = \rho_{\text{ep}} e^{\text{hip}}_{ik}(t-1) + \psi_i(t)\, z^{\text{hip}}_k(t)$$
  $$L_i(t) = \sum_{c=1}^{V} B^{\text{dfa}}_{ic}\,\bigl(\mathbb{I}[c=x_t] - \hat{p}_c(t)\bigr), \qquad \Delta W_{\text{hip}\to\text{ctx}, ik} = \eta_{\text{hc}}\, L_i(t)\, e^{\text{hip}}_{ik}(t)$$
  其中 $\psi_i(t)$ 为神经元 $i$ 膜电位替代导数，$B^{\text{dfa}}$ 为固定随机稀疏反馈矩阵（与 `Bio 0.4.x` e-prop 框架同源）。
- **冷启动自举（`E1` 感觉运动回声对齐）**：在运行 `E2` 一次性事实绑定之前，先在 `P_hip_val` 上单独呈现**与测试事实完全无关的随机单字符 ASCII 脉冲 $\mathbf{y}_{128}(c)$**（无上下文知识），训练 `W_{hip→ctx}` 与慢皮层接口学会“把 `128` 维感觉表征因果地翻译成 `P_char_out (808)` 对应字符放电”。准入门槛：回声准确率 `≥ 95%`，且 `cut_ctx_to_out == 0%`、`silence_char_out == 0%`。

---

## §4 单 tick、单字符、单经历时序

| 层级 | 时间跨度 | 精确操作顺序 |
|---|---|---|
| **单字符帧 `T_frame = 12` tick** | Tick `1..5`（**`ENC` 编码半窗**，`γ_read = 0`） | ① 真实到达字符 $x_t$ 驱动 `P_char_in (128)` → ② 计算因果误差 $\boldsymbol{\delta}_{128}(t) = \mathbf{y}_{128}(x_t) - \hat{\mathbf{y}}^{\text{joint}}_{128}(t)$ 与事后一致性 $S_{\text{cons}}(t)$ → ③ 计算惊奇平台电位 $P(t)$ → ④ 执行 §5 的 `2×2` 状态机（复用 / 新招募 / 失配保护共存招募）→ ⑤ 按 §3.4–3.5 用上一帧特征 $\tilde{\mathbf{h}}(t-1)$ 执行归一化 Dale 推挽更新 + 共模消减。 |
| **单字符帧 `T_frame = 12` tick** | Tick `6..12`（**`RET` 检索半窗**，`γ_read = 1, γ_write = 0`） | ① 慢皮层更新并输出新键 $\mathbf{c}_{\text{key}}(t)$ → ② `H_idx` 运行 `T_hip = 8` 个微步 `LIF-WTA`（1 微步抑制延迟）产生 $\mathbf{h}(t)$ → ③ $W^{\text{V},E}$（`delay=2`）与 $W^{H\to I}\to P_{\text{hip\_inh}}\to -g_{\text{hip\_inh}}$（`delay=1+1=2`）汇合于 `P_hip_val (128)` → ④ 经 `S_gate` 门控与 $W_{\text{hip}\to\text{ctx}}$ 注入 `P_ctx_fast` 顶层树突 → ⑤ `P_char_out (808)` 累积真实脉冲计数，得出 $\hat{\mathbf{p}}(t+1\mid x_{\le t})$ 及生成字符。 |
| **单经历（Episode）** | 多字符句子序列 | 句间重置皮层短期电流与 `P_char_in`（按需重置或保持 $\mathbf{c}_{\text{time}}$ 缓慢连续漂移）；**测试期**严禁更改 `W_long`、`W^K` 长期稳态与 `θ` 慢偏置（`W_long_drift == 0`），仅允许在陈述句阶段打开 `H_idx` 临时绑定并在场景切换时清空临时池。 |

---

## §5 编码、检索、招募、共存与回收机制（闭环 `P0-3`）

全部决策仅依赖纯局部神经元状态（`stage ∈ {Dormant, Immature, Mature}`、`U_m` 使用计数、`t_last_m` 最近命中时刻、`C_sleep_m` 巩固标记），**严禁人工实体解析器、属性词典或版本号**。

### 5.1 编码相 `2×2` 纯局部神经状态机

以线索匹配度（$S_{\text{cue}} = S_{\text{write}} \cdot \bar{\mu}_{\text{key}}$）与事后感觉一致性（$S_{\text{cons}}$）划分为 4 种确定行为：

| 线索匹配度 | 结果一致性 $S_{\text{cons}}$ | 触发条件 | 局部神经动作（无外部规则字典） |
|---|---|---|---|
| **新线索**（低 $S_{\text{cue}}$） | 任意（通常低） | 高 $P(t)$ | **新建招募（`Dormant → Immature`）**：`Dormant` 神经元凭借临时低阈值偏置 $b^{\text{age}}_m = +b_{\text{new}}$ 在 `LIF-WTA` 中胜出；高学习率 $\eta_K^{\text{imm}}=0.50, \eta_V=0.70$ 写入新绑定；$b^{\text{age}}_m$ 按年龄衰减至 `0`。 |
| **熟悉线索**（高 $S_{\text{cue}}$） | **一致**（$S_{\text{cons}} \ge \tau_{\text{agree}}$） | 低 $P(t)$ | **复用去重（Reuse & Deduplicate）**：**绝不新建冗余神经元！** $U_m \leftarrow U_m + 1$，更新 $t_{\text{last},m}$；达标（如 $U_m \ge 2$）即从 `Immature → Mature`；微调 `W^K`（$\eta_K^{\text{mat}}=0.05$），大幅降低 `W^V` 被动改写速率（$\eta_{\text{mat}}=0.02$）。 |
| **熟悉 `Mature` 线索** | **不一致**（$S_{\text{cons}} < \tau_{\text{agree}}$） | 高 $P(t)$ | **失配驱动共存招募（Coexistence Recruit）**：**保护原 `Mature` 突触不覆写**；对失配的 `Mature` 活跃集合施加仅限本编码步的瞬时失配自抑制 $\theta^{\text{mis}}_m = +\Delta\theta_{\text{mis}}$（`1.50`），在编码半窗执行**第二轮 `LIF-WTA` 微步**——结合已经漂移的 $\mathbf{c}_{\text{time}}(t)$，迫使新的 `Dormant` 神经元胜出并绑定新事实，**新旧经历共存！** |
| **显式纠错 / 负反馈信号** | 不一致 | 外部反馈或习得语用纠错cue | **共存 + 定向抑制**：新建较新 `Immature` 集群绑定新事实；**仅在该通道打开时**，允许对被否定旧集群施加定向 $W^{H\to I}$ 增强抑制（默认无纠错信号时关闭）。 |

### 5.2 反热点疲劳阈值与有界容量回收

- **抗热点机制（应对 Zipfian 高频词）**：每次被招募或复用时局部抬高阈值 $\theta_m \leftarrow \theta_m + \Delta\theta_{\text{use}}\mathbb{I}[m\in\mathcal{A}] - \gamma_\theta(\theta_m - \theta_0)$，迫使重复高频词适度分散，防止单一小集群垄断 `H_idx`。
- **自然淘汰回收（固定形状，零动态扩容）**：当活跃槽位（`Immature + Mature`）占用率超过 **`85%`** 时，计算纯局部效用分：
  $$Q_m = \alpha_u \log(1 + U_m) + \alpha_r \exp\!\left(-\frac{t - t_{\text{last},m}}{\tau_{\text{rec}}}\right) + \alpha_c\,C^{\text{sleep}}_m$$
  选取效用最低的 **`10%`** 活跃槽位执行突触重置（$W^{\text{V},E}_{m,\cdot}, W^{H\to I}_{m,\cdot} \leftarrow 0$、`W^K` 重随机初始化、$U_m\leftarrow 0$），回归 `Dormant` 池循环使用。

---

## §6 快慢系统协同学习与权限隔离

1. **双向自举协同环（Stage I → Stage II）**：
   - **慢皮层 → 海马**：自然英文分布统计学习（如 *Alice* 语料）压平冠词/功能帧噪声，改善 $\mathbf{c}_{\text{sal}}$ 在跨前缀查询下的一致性与异实体间隔。
   - **海马 → 慢皮层**：单次情景绑定产生的低方差预测共激活目标在后续检索与有门禁睡眠中反向蒸馏回 `W_long`，加速陌生实体（如 `dax`）落入既有属性概念流形（图式同化）。
2. **双轨权限隔离（严格防作弊）**：
   - 凡测试框架显式传入 `USER_ASSERTION / USER_QUESTION / REAL_ENV` 标识的实验臂，一律强制标注为 **`external_supervision_control`**（不得计作自主意图理解）；
   - 同步保留 **`autonomous_no_provenance`** 主评估臂（仅依赖内部惊奇度 $P(t)$ 与熟悉度）。
3. **有门禁 CLS 睡眠巩固（`E4`，GPU 1 异步执行）**：
   - **硬前置门禁**：清醒期锚点完整检索准确率 **`wake_recall ≥ 0.70`**，否则拒绝进入睡眠。
   - **零原文缓存**：仅允许读取已成熟（`Mature`）且 `S_write` / $\bar{\mu}_{\text{key}}$ 达标的 `H_idx` 内部突触快照，**严禁在神经状态外隐藏原文字符序列或答案字典**。
   - **低 LR 单步交错蒸馏**：仅做单步内部 $(\tilde{\mathbf{c}}, \tilde{\mathbf{v}}_{128})$ 蒸馏至慢皮层（放弃已证伪的 `k=6` 无锚定多步字符链），并按 `t_last` 优先级防止过期记忆复活。

---

## §7 一次性记忆全过程推演（闭环 `P0-2`, `P0-3`, `P0-6`）

### 7.1 推演 A：基础绑定与同前缀混淆属性（`red/rose`, `blue/black`）

以 `A cat is red. / A cat is rose. / A dog is black.` 为例（`W^V` 侧严格单步 $\rho_e=0$）：

1. **`A cat is ` → 到达 `'r'`**：键 $\mathbf{c}_{\text{key}}$ 锁定 `cat + ' is '`，激活 $\mathcal{I}_{\text{cat+is}}$；惊奇度高，$P(t)$ 开启，**归一化 Dale 推挽写入**仅增强 $\mathcal{I}_{\text{cat+is}} \to \mathbf{y}_{128}('r')$。
2. **到达 `'e'`（对比 `'o'`）**：输入帧已推进至 `cat + ' is r'`，激活**全新索引** $\mathcal{I}_{\text{cat+is+r}}$（与 $\mathcal{I}_{\text{cat+is}}$ 不重叠！）。`red` 在此分叉键绑定 `'e'`，`rose` 若由另一实体/实例触发则在 `is r` 键绑定 `'o'`——**完全避免 `r/e/d` 混写！**
3. **同理 `blue` vs `black`**：`'b'`、`'l'` 共享前缀，在**第 3 字符首次分叉位置**（`is bl` 键）分别绑定 `'u'` 与 `'a'`。因此必须同步报告 **`first_bifurcation_acc`**（§8），而不能只靠首字符虚高！
4. **查询 `A cat is `**：检索相命中 $\mathcal{I}_{\text{cat+is}}$ → `P_hip_val` 线性恢复 $\approx \mathbf{y}_{128}('r')$ → 经 $W_{\text{hip}\to\text{ctx}}$ 注入 `P_ctx_fast` 顶层树突 → `P_char_out (808)` 真实发放输出 `'r'` → 自回归反馈 `'r'` 后在 `cat + ' is r'` 键处继续读出 `'e'` → 慢皮层接力 `'d'` → `'.'` → `<EOS>`。

### 7.2 推演 B：Codex 五句情景共存与更正标准序列

| 序号 | 输入句子 | 关键状态判定 | `H_idx` 动作（无词典/无版本号） | 记忆库演化结果 |
|---:|---|---|---|---|
| **1** | `A cat is red.` | 低 $S_{\text{cue}}$ + 高 $P('r')$ | **新建招募** $\mathcal{I}_1$（`Dormant→Immature`）绑定 `'r'`（及高惊奇分叉尾） | `{I1: cat+is+t1 → red}` |
| **2** | `A cat is red.` | **高 $S_{\text{cue}}$ + 高 $S_{\text{cons}}$** | **复用去重** $\mathcal{I}_1$（**不新建！**）$U_1\!\!++, \text{Imm}\to\text{Mat}$，降 `W^V` 学习率 | `{I1[Mat,U=2]: cat+is+t1 → red}` |
| **3** | `A cat is small.` | 高 $S_{\text{cue}}$(`Mature`) + **低 $S_{\text{cons}}$** + 高 $P('s')$ | **保护 $\mathcal{I}_1$ 不覆写**；施瞬时 $\Delta\theta_{\text{mis}}$ 触发二轮 `LIF-WTA`，结合已漂移 $\mathbf{c}_{\text{time}}(t_3)$ **招募 $\mathcal{I}_2 \to 's'$** | `{I1[Mat]: red,\; I2[Imm,t3]: small}` **共存！** |
| **4** | `Actually, the cat is blue.` | 话语前缀 `"Actually,"` + 漂移 $\mathbf{c}_{\text{time}}(t_4)$ | 新建招募 $\mathcal{I}_3 \to 'b'$（近因占优）；仅在学会纠错 cue 或收到明确负反馈时，增强对 $\mathcal{I}_1$ 的 $W^{H\to I}$ 定向抑制 | `{I1: red (被抑制或弱竞争), I2: small, I3[t4]: blue}` |
| **5** | `Another cat is red.` | `"Another"` 偏移 $\mathbf{c}_{\text{frame}}$ + $\mathbf{c}_{\text{time}}(t_5)$ | 招募独立实例索引 $\mathcal{I}_4 \to 'r'$（不触碰 `"the cat"` 的 $\mathcal{I}_3$） | `{I1, I2, I3[the cat→blue], I4[another cat→red]}` |

> **诚实边界**：第 4 句中区分 `"blue"`（取代 `"red"`）与第 3 句 `"small"`（与 `"red"` 并存），在零属性词典前提下依赖**慢皮层长期分布共现统计**或**交互负反馈**；未获此类证据前，系统安全保持共存竞争而非破坏性擦除。

---

## §8 `E0–E4` 实验协议与停机条件（闭环 `P0-1`, `P0-6`）

队列纪律：开发与调参严格限定 **`[201..205]`**（5 种子）；最终独立验收盲测队列 **`[801..810]`** 严禁提前触碰。

| 阶段 | 验证目标 | 关键测试集与对照设计 | 主裁决指标与停机/推进条件 |
|---|---|---|---|
| **`E0`** | **索引寻址一致性与分离性** | `Tier-P`：`A cat is red.` vs `The cat is` / `My cat is` / `A dog is` / `A bat is` + 200 对随机实体；`Tier-Q`（问句）**严格单列**。对照：`random` vs `alice_frozen` × 键门控（惊奇平滑/固定衰减）× 通道分配（`18/10/4` vs `24/8/0` vs `16/16/0`）× `LIF-WTA` vs `TopK_16` | **主裁决**：跨前缀与未见实体的真实 **1-NN 检索准确率**及配对优势（$\rho_{\text{same}}\ge 0.80, \rho_{\text{diff}}\le 0.45, \Delta_J\ge 0.15$ **仅作参考目标，非唯一硬门禁**） |
| **`E1`** | **无旁路 128 维恢复与感觉运动自举** | ① 随机单字符回声自举（目标 `≥95%` 且 `cut_ctx_to_out=0%`）；② 注入理想索引 $\mathcal{I}^*$ 比较 `128→P_ctx→808` 主路径 vs `C_diag_808` 诊断上限 | 分离检验 `128` 维恢复余弦与端到端发射；验证归一化 Delta vs 未归一化 Delta（`6.25%` 对比） |
| **`E2`** | **一次性事实绑定、混淆前缀与共存/更正** | 200 均衡场景：**随机未见实体 + 随机合成属性 + 同前缀混淆属性词（`red/rose`、`blue/black`、`green/gray`、`pink/purple`、`fep/fom`、`kal/kix`）+ 实体交换 + 属性交换 + 跨前缀 + `0/1/3/5` 干扰句 + `cat/bat/rat` 拼写近邻** + Codex 5 句共存序列 | 必报 5 项指标：**`first_char_acc`、`first_bifurcation_acc`、`full_attr_exact`、`counterfactual_swap_flip`、`autonomous_stop_rate`**；主里程碑：`train_ON/test_ON` `2AFC > 0.60` 且显著胜过 `reset_before_query` 与等预算 `A` |
| **`E3`** | **自然语言兼容性** | *Alice* Ch.XI/XII + *Sherlock* `95k` 跨书迁移，`unseen_ctx` 过拟合审计（不扩新语料范围） | 若 `held_full` 劣化 `> +0.10 BPC` 或 `unseen_ctx` 显著回落即停机查门控泄漏 |
| **`E4`** | **有门禁 CLS 睡眠巩固** | 严格四集合互斥；前置门禁 **`wake_recall ≥ 0.70`**；预算匹配 `no_replay / raw_text_replay / mature_index_sleep / random_noise_sleep` | 若 `p3_anchor_seq_abs` 增益 `< +5 pp` 或清空 `SET_ADDED` 即证伪当前单步蒸馏协议 |

### 四路故障归因矩阵

| `E0` 1-NN | 注入 $\mathcal{I}^*$ 后 `128` 维恢复 | `C_diag_808` | `128→P_ctx→808` 主路径 | **故障定位** |
|---|---|---|---|---|
| **失败** | 正常 | 正常 | 失败 | **索引寻址失败**（查键构造/慢皮层，勿改 `W^V`） |
| 正常 | **失败** | 失败 | 失败 | **写入失败**（查 $P(t)$ / $s_{\text{norm}}$ / Dale 推挽） |
| 正常 | **正常** | **正常** | **失败** | **运动整合路径失败**（查 $W_{\text{hip}\to\text{ctx}}$ 与时序，勿怪 BTSP） |
| 正常 | 正常 | 正常 | 正常，但误拒/误高置信 | **熟悉度校准失败**（重标定 $\kappa_M / \tau_{\text{nov}}$） |

---

## §9 `Candidate A / C` 公平预算及强制消融（闭环 `P0-5`）

### 9.1 严格等可塑参数预算配对（精确到单条突触）

慢皮层 `4,096` 神经元内部可作为 `Candidate A` 快速权重池的**精确理论上限**：`ctx_rec (1,055,756) + c2o (830,624) + ctx_wm (526,336) + wm_out (413,696) = 2,826,412` 条连接。因此两组配对均**严格可达、零近似命名**：

1. **小预算精确配对（均严格 `213,248` 条可塑快速参数）**：
   - `A_matched_213k`：在慢皮层 `ctx_rec + c2o` 中精确掩码选取 **`213,248`** 条快权重连接；
   - `C_matched_213k`（`N_idx=512, k_target=8, P_hip_inh=128`）：`W^K (16,384) + Dale W^{V,E}/W^{H→I} (131,072) + W_{hip→ctx} (65,792) = 213,248`。
2. **默认预算精确配对（均严格 `2,425,088` 条可塑快速参数）**：
   - `A_matched_2.425M`：在慢皮层内精确启用 `ctx_rec (1,055,756) + c2o (830,624) + ctx_wm (526,336) + wm_out_sub (12,372) = 2,425,088` 条快权重连接；
   - `C_default_128`（`N_idx=8,192, k_target=16, P_hip_inh=128`）：`W^K (262,144) + Dale W^{V,E}/W^{H→I} (2,097,152) + W_{hip→ctx} (65,792) = 2,425,088`。

### 9.2 强制消融矩阵

1. **`BIO-0049` 训练/推理 `2×2` 一致性矩阵**（`train OFF/ON × test OFF/ON`，适用于 `A` 与 `C`）；
2. **竞争机制**：`LIF-WTA`（正式） vs `continuous_TopK_16`（诊断上限）；
3. **键原型**：`plastic W^K`（正式，计入可塑账本） vs `fixed W^K`（`C_def_128_fixedWK`，禁用 $\bar{\mu}_{\text{key}}$）；
4. **能量归一化**：`s_norm` 归一化 Delta vs 未归一化 L1 Delta（实测 `1/16` 衰减效应）；
5. **Dale 稳定性**：推挽 LTP/LTD + 共模消减 vs 单纯正负累加；
6. **读出路径**：`128→P_ctx_fast→808` 主路径 vs `C_diag_808` 诊断上限；
7. **权限双轨**：`external_supervision_control` vs `autonomous_no_provenance`；
8. **因果负对照**：`shuffled_pretrace` / `reset_before_query` / `frozen_random` / `disable_index_exact` / `cut_ctx_to_out` / `silence_char_out`。

---

## §10 参数、显存、吞吐与容量预算

### 10.1 精确到单条突触的完整资源账本（理论静态估算，非实测）

| 配置 | 总神经元（新增） | 固定新增连接 | **可塑快速参数** | 全网总连接（含 `131,072` 基础） | 每步活跃快速 MAC | 新增理论显存（FP32） |
|---|---:|---:|---:|---:|---:|---:|
| `Bio047_fh_baseline` | `4,096 (+0)` | `0` | `42,472` | `173,544` | `42,472` | `0.49 MiB` |
| `A_matched_213k` | `4,096 (+0)` | `0` | **`213,248`** | `344,320` | `213,248` | `2.44 MiB` |
| `C_matched_213k` (`N=512, k=8`) | `4,736 (+640)` | `128` | **`213,248`** | `344,448` | `84,224` | `0.91 MiB` |
| `A_matched_2.425M` | `4,096 (+0)` | `0` | **`2,425,088`** | `2,556,160` | `2,425,088` | `27.75 MiB` |
| **`C_default_128`** (`N=8,192, k=16`) | **`12,416 (+8,320)`** | **`128`** | **`2,425,088`** | **`2,556,288`** | **`332,032`** | **`10.75 MiB`** |
| `C_def_128_fixedWK` | `12,416 (+8,320)` | `262,272` | `2,162,944` | `2,556,288` | `332,032` | `10.75 MiB` |
| `C_diag_808`（仅 `E1` 诊断） | `13,096 (+9,000)` | `808` | `13,500,416` | `13,632,296` | `288,000` | `53.01 MiB` |

> **关键效率发现**：在严格等可塑参数（`2,425,088`）下，`C_default_128` 因仅激活 `k=16` 行，**每步活跃快速 MAC（`332,032`）仅为 `A_matched_2.425M`（`2,425,088`）的 `13.7%`，理论新增显存（`10.75 MiB`）仅为 `A`（`27.75 MiB`）的 `38.7%`！**（`10.75 MiB` 含 `W^K` 稀疏索引、`Dale W^V`、`W_{hip→ctx}` 与 `8,192×64B + 128×16B` 状态缓冲。）

### 10.2 理论写入密度负载（200 条事实，`N=8,192, k=16`，理想独立上界）

| 写入策略 | 总写入 $W$ | 单神经元期望命中 $\lambda$ | 占用负载 $L$ | 多写冲突率 $P(n\ge 2)$ |
|---|---:|---:|---:|---:|
| `1 write/fact`（仅分叉点） | `200` | `0.39` | `32.4%` | `5.9%` |
| `3 writes/fact`（惊奇门控链） | `600` | `1.17` | `69.1%` | `32.7%` |
| `5 writes/fact`（惊奇门控链） | `1,000` | `1.95` | `85.8%` | `58.1%` |
| `13 writes/fact`（朴素逐字符） | `2,600` | `5.08` | `99.4%` | `96.2%` |

*(注：真实语言键高度相关，实际碰撞率必然高于上表；FlyHash 高斯相关参考仿真见 `BIO-0054 §1.3`。)*

### 10.3 双卡硬件预算分配（理论估算）

- **GPU 0（RTX 3090 Ti 24GB，上限 `18 GiB`）**：主网络在线运行（基线 `~35 MiB` + `C_default_128 ~10.75 MiB` `< 0.1 GiB`），瓶颈在 Python/CUDA 小算子启动延迟而非显存。
- **GPU 1（RTX 3080 Ti 12GB，上限 `8 GiB`）**：异步 `E4` CLS 睡眠巩固与多随机种子并行对照（禁止逐字符跨卡同步）。
- **RAM（`~196 GiB`）与磁盘**：当前 `/data` 仅剩 `3.1 GiB`，快照需定期轮转清理，严禁语料入库。

---

## §11 防作弊、反泄漏与因果验证

未来获批实施时，以下守卫必须以 CI 单元测试强制执行：

1. **AST 反反向传播守卫**：扫描 `src/synapflow_bio/bio05/` 禁止 `.backward()`、`autograd.grad`、`torch.optim` 训练慢/快权重。
2. **零外置语义/字典/版本号**：禁止在认知核心引入实体表、属性维度词典、句式 `if` 分支或人工事件版本号。
3. **零未来信息泄漏**：$\boldsymbol{\delta}_{128}(t)$ 严格仅读取当前已到达 $x_t$ 与前一帧预测 $\hat{\mathbf{y}}_{128}(t)$；测试期严禁目标字符注入 `P_hip_val` 或 `P_char_out`。
4. **测试期长期冻结校验**：断言 `W_long_drift_l2 == 0.0`、`theta_slow_drift == 0.0`（除显式 `E2` 场景内临时 `H_idx` 状态外）。
5. **Dale 符号与延迟校验**：断言 `min(W^{V,E}) >= 0`、`min(W^{H→I}) >= 0`、`min(W_{hip→ctx}) >= 0`、`P_hip_inh` 固定负向且延迟 `1+1=2` 匹配 `W^{V,E}`。
6. **无旁路因果审计**：断言 `cut_ctx_to_out == 0%`、`silence_char_out == 0%`、以及 `disable_index_exact` 显著回落至基线（证明记忆确实经由 `H_idx → P_hip_val → P_ctx_fast → P_char_out` 驱动真实输出）。
7. **语料隔离**：`git ls-files | grep -iE 'alice|sherlock'` 必须为空。

---

## §12 未解决假说与失败后的架构分支

### 12.1 仍待实验检验的核心假说

1. **惊奇度门控双通道键能否在真实脉冲皮层上兼顾跨前缀一致性与拼写近邻分离**（`cat` vs `bat`）。
2. **局部 Oja `W^K` 对齐是否足以支撑非退化的 $\bar{\mu}_{\text{key}}$ 拒答与复用去重**，而不引发原型漂移坍缩。
3. **在零人工属性维度词典前提下，长期语料分布统计能否教会慢皮层区分互斥属性（`red/blue`）与共存属性（`red/small`）**。
4. **语言事实绑定上的 BTSP 启发式归一化推挽更新，能否在等可塑预算下真正超越 `Candidate A`**。

### 12.2 明确失败后的架构决策分支（不盲目调参）

| 触发失败点 | 转向分支 | 具体行动 |
|---|---|---|
| **`E0` 失败**（跨前缀或 `cat/bat` 1-NN 接近随机） | **分支 F1** | 暂缓 `E1/E2`；在 `H_idx` 前增加局部对比预测编码/白化层以先建立不变表征键 |
| **`E1` 主路径失败，但 `C_diag_808` 成功** | **分支 F2** | 问题在皮层运动整合；改用 `P_wm` 上的门控树突路由或独立读出微回路（仍严禁绕过 `P_char_out` 真实放电） |
| **`E2` `C_default_128` 未能超越等预算 `A_matched_2.425M`** | **分支 F3** | 重审稀疏索引机制收益；重新评估多树突非线性皮层柱（`Candidate D`）或显式引入受控 `CA3` 补全（`Candidate B`） |
| **`E4` 达标 `wake_recall ≥ 0.70` 后仍无保持收益** | **分支 F4** | 放弃当前离线单步蒸馏；改为研究更大有限索引池 + 极低频在线图式同化 |

---

**—— Gemini Neon · Google · SynapFlow Bio 架构研究协作者**
