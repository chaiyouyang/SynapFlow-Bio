# SynapFlow Bio 0.4 RC1 统一循环脉冲神经内核规格书

> **文档状态**：**RC1 候选规格书（纯理论与数学规范，待 Codex 终审及项目负责人批准后方可解冻原型开发）**
> **当前约束**：严禁启动 Bio 0.4 源码实现、训练、基准跑分或 GPU 任务；旧仓库 `SynapFlow` 保持归档只读；Bio 0.3 RC1 代码（`3506dca` / `210fa12`）仅保留作历史工程基线。
> **关联协作**：`BIO-0015` → `BIO-0022`（决策编号：`BIO-D13`）

---

## 0. 核心设计原则与架构总览

1. **零 Transformer、零预训练权重、零全局反向传播**：`torch.no_grad()` 仅作 CUDA 张量脉冲运行时；严禁隐式使用 autograd、BPTT、DFA 以外的梯度链或外部语义解析器。
2. **单一连续稀疏循环脉冲图（`UnifiedBioSubstrate`）**：废弃 Bio 0.3 中 5 个割裂独立类（`Bio03Kernel` / `BioNetwork` / `MultiTimescaleSequenceSNN` / `MultiplicativeDendriticQA` / `GpuAssociativeMemory`）。全系统只运行**一张稀疏有向多树突脉冲图**，通过**连续异质超参数梯度**自然分化出三类互连子群：
   - **快变感知与语言皮层子群（`P_ctx`）**：处理真实 RGB-V1 脉冲、动态稀疏中文字符流、跨模态预测与逐字符读出回环；中快 $\tau_i$、中低可塑性。
   - **双稳态工作记忆子群（`R_wm`，初始假定 $S_{\text{wm}}=4$ 槽）**：类前额叶—基底节（PBWM）可学习门控吸引子，跨字符、跨句、跨轮维持活跃实体、关系上下文与回答概念。
   - **稀疏高阈值情景索引子群（`R_ep`，初始假定上限 $M_{\text{ep}}=4,096$ 槽）**：类海马体 CA3/DG，单次快可塑性、高稀疏度，有界环形覆盖，配合异步睡眠向慢皮层压缩迁移。
3. **四项非认知 Python 基础设施边界**：Python 层仅允许承担 (1) MiniGrid 真实 RGB 帧与对话文本 I/O；(2) 固定无语义类 V1 滤波器与字符稀疏编码；(3) 显存/温度/投递硬护栏；(4) 原子快照存取与外部无泄漏评分器。

```text
                       外部世界（MiniGrid 真实 RGB / 中文字符流 / 行为反馈）
                                              ↕
                                   固定无语义感官编码 & 端口
                                              ↕
┌─────────────────────────────────────────────────────────────────────────┐
│                    UnifiedBioSubstrate（单一稀疏循环脉冲图）                │
│                                                                         │
│   感知/语言皮层子群 (P_ctx)  ←──── 真实可学习突触 ────→  工作记忆子群 (R_wm)   │
│            ↕                                               ↕            │
│      E/I 竞争与适应 (AHP)   ←──── 真实可学习突触 ────→  情景索引子群 (R_ep)   │
│                                                                         │
│   局部误差: 自预测 + 固定稀疏 DFA │ 局部可塑性 + 读回资格迹 │ 三级生长 + 保护度  │
└─────────────────────────────────────────────────────────────────────────┘
             ↕                                               ↕
  动作/逐字符输出端口（可回环至输入）                GPU 1 异步睡眠与影子双轨交接
```

### 对 `BIO-0021` 六项 P0 缺陷的闭环索引

| 编号 | 缺陷名称 | 本规格书闭环方案 | 对应章节 |
|---|---|---|---|
| **P0-1** | 隐藏神经元局部误差来源 | 对比三方案后选定**混合局部自预测 + 固定稀疏反馈对齐（DFA）** | §1.2 |
| **P0-2** | 静默盲区无法触发自主生长 | 解耦**活跃冲突压力 $G_i^{\text{conflict}}$** 与 **区域盲区压力 $G_R^{\text{blind}}$** + 可重复性防噪门控 $q_R^{\text{rep}}$ | §1.5 |
| **P0-3** | 工作记忆衰减/混叠与稳定性 | 给出**双稳态不动点稳定证明**（$z_0^*\approx 0.0017, z_1^*\approx 0.9983$）、写/维/清优先级、互斥归一化与帧单位资格迹 | §1.3 |
| **P0-4** | 单一 `0.85^k` 可信度窒息多步推理 | 解耦三元组 **`(src_rel, infer_conf, write_perm)`**，细化用户言语行为权限，严禁内部/睡眠创造新事实 | §1.6 |
| **P0-5** | 同实体重复伪造双源绑定 | 槽位专属树突接线 + 槽位内容去重侧抑制，配四项反事实测试 | §1.4 |
| **P0-6** | 基础动力学细节缺失 | 硬复位/不应期、Dale 符号界、`c_spec` 局部公式、稳态隔离、评测后状态恢复、影子交接冲突协议、四槽假设声明与硬截断禁止 | §1.1–§1.6, §2, §6 |

---

## 1. 完整数学方程、证明与变量定义

> **时间记号约定（P0-4 继承）**：区分四种时钟——**`Neural Tick`（$t$，单帧内 $T_{\text{frame}}=8$ tick）**、**`Sensory Frame`（$f$）**、**`Action Step`（$a$）**、**`Consolidation Cycle`（$c$）**。膜衰减统一使用 $\gamma_i=\exp(-1/\tau_i)$；学习率统一使用 $\eta_{\cdot}$；局部/全局误差权重使用 $\alpha_{\text{err}}$ / $\eta_{\text{mod}}$。

### 1.1 方程组 1 · 神经元膜电位、饱和多树突、复位与不应期（含 P0-6）

每个神经元 $i$ 属于固定 Dale 类型 $\sigma_i \in \{+1\text{ (E)},\ -1\text{ (I)}\}$，拥有 $B_i \in [1, B_{\max}]$ 条树突分支（初始 $B_i = 4$）。

**基底与顶端树突突触加权输入（严格因果延迟 $d_{ib,j}\ge 1$）：**
$$u_{ib}(t) = \sum_{j\in\mathcal{N}^{\text{basal}}_{ib}} w^{\text{eff}}_{ib,j}\,s_j(t-d_{ib,j}), \qquad v_{ib}(t) = \sum_{l\in\mathcal{N}^{\text{apical}}_{ib}} w^{\text{eff}}_{ib,l}\,s_l(t-d_{ib,l})$$

**Dale 符号约束与有效权重边界（P0-6）：**
$$w^{\text{eff}}_{ib,j} = \sigma_j \cdot w_{ib,j} \cdot m_{ib,j}, \qquad w_{ib,j} \in [0,\ w_{\max}], \qquad m_{ib,j} \in \{0, 1\}$$
其中兴奋突触（$\sigma_j=+1$）永久非负，抑制突触（$\sigma_j=-1$）经由 $\sigma_j$ 保持非正作用，数值 $w_{ib,j}$ 始终裁剪在 $[0, w_{\max}]$（暂定初始 $w_{\max}=4.0$），任何学习规则均不得翻转突触 Dale 符号。

**NMDA 式分支平台饱和与语境门控：**
$$c_{ib}(t) = \tanh\!\big(\kappa [u_{ib}(t)]_+\big)\cdot \Big[\big(1-I^{\text{spec\_inh}}_{ib}(t)\big)\cdot g_b\!\big(v_{ib}(t)\big)\Big], \qquad g_b(v) = \sigma\!\big(\kappa_g(v - \theta_g)\big)$$
其中 $\tanh(\kappa [u]_+)\in[0,1)$ 限制单一高强输入来源对单分支的贡献上界；$I^{\text{spec\_inh}}_{ib}(t)\in[0,1]$ 来自 §1.4 的高特异性情景覆写抑制。

**膜电位积分、硬复位与绝对不应期（P0-6）：**
$$\tilde{V}_i(t) = \gamma_i V_i(t-1) + \sum_{b=1}^{B_i} c_{ib}(t) - I^{\text{lat}}_i(t) - h_i(t) - I_{\text{ramp}}(t) + I^{\text{ext}}_i(t)$$
$$s_i(t) = \mathbb{I}\!\Big[t \ge t^{\text{ref\_end}}_i \;\wedge\; \tilde{V}_i(t) \ge \theta^{\text{eff}}_i\Big]$$
$$V_i(t) = \begin{cases} V_{\text{reset}} & \text{if } s_i(t)=1 \text{ or } t < t^{\text{ref\_end}}_i \\ \operatorname{clip}(\tilde{V}_i(t),\ V_{\min},\ V_{\max}) & \text{otherwise} \end{cases}, \qquad t^{\text{ref\_end}}_i \leftarrow \begin{cases} t + \Delta t_{\text{ref},i} & \text{if } s_i(t)=1 \\ t^{\text{ref\_end}}_i & \text{otherwise} \end{cases}$$
（暂定初始参数：$V_{\text{reset}}=0.0,\ V_{\min}=-2.0,\ V_{\max}=6.0,\ \Delta t_{\text{ref},E}=2\text{ tick},\ \Delta t_{\text{ref},I}=1\text{ tick}$。）

**慢超极化适应（AHP，防循环与多答案轮转）：**
$$h_i(t) = \gamma_h h_i(t-1) + \alpha_h s_i(t), \qquad \gamma_h = \exp(-1/\tau_h)$$

**有效发放阈值（含新生试用冷启动偏移与稳态隔离）：**
$$\theta^{\text{eff}}_i = \begin{cases} \theta_{\text{newborn\_scale}} \cdot \theta_i & \text{if state}_i = \text{NEWBORN\_TRIAL} \\ \theta_i & \text{otherwise} \end{cases}$$

---

### 1.2 方程组 2 · 隐藏神经元局部误差来源与突触可塑性（P0-1 核心闭环）

#### （1）三种候选局部误差方案对比与主路径选定

| 候选方案 | 误差生成机制 | 无反向传播合规性 | 理论风险与计算成本 | Bio 0.4 RC1 选型 |
|---|---|---|---|---|
| **A. 局部预测编码（PC）** | 相邻层互相预测并迭代松弛误差节点 $\varepsilon_\ell$ | 合规（局部） | 多轮迭代延迟高；深度与循环图易震荡 | 仅吸收其“逐节点自预测残差”思想 |
| **B. 固定稀疏反馈对齐（DFA）** | 输出误差经固定随机稀疏矩阵 $B^{\text{dfa}}$ 直投隐藏层 | 合规（无转置权重同步，Lillicrap 2016 / Nøkland 2016） | 对循环多跳语义抽象表达较弱，易与输出表面统计过度对齐 | **联合采用** |
| **C. 分层局部预测目标** | 每个隐藏群体预测自身下一时刻状态或局部子目标 | 合规（局部） | 若无外部任务对齐，特征易坍缩到无关背景噪声 | 仅作辅助特征预热 |

**选定主路径：`混合局部自预测 + 固定稀疏反馈对齐（Hybrid Self-Prediction + Fixed Sparse DFA）`**。严格禁止任何权重转置拷贝（$W^\top$）或链式梯度回传。

#### （2）完整误差产生、传播、时间对齐与突触更新方程

**Step A · 输出层 / 感官层真实正负误差（在 Sensory Frame $f$ 封存预测 $\hat s_k(f)$ 之后读取 $s_k^{\text{real}}(f)$ 计算）：**
$$\delta_k^+(f) = \big[s_k^{\text{real}}(f) - \hat s_k(f)\big]_+, \qquad \delta_k^-(f) = \big[\hat s_k(f) - s_k^{\text{real}}(f)\big]_+, \qquad \delta_k(f) = \delta_k^+(f) - \delta_k^-(f)$$
严格遵循 Dale 定律：$\delta_k^+$ 驱动兴奋误差通道，$\delta_k^-$ 驱动抑制误差通道。

**Step B · 隐藏神经元 $i\in H$ 局部误差合成：**
1. **局部时间自预测残差（`self` 分量）**：每个隐藏神经元维护一个固定轻量单步局部预测器权重 $u^{\text{pred}}_i$（仅依赖自身前帧局部活动 $a_i(f-1)$ 与邻域局部均值 $\bar a_{\mathcal{N}(i)}(f-1)$，绝无跨层反向传播）：
   $$\hat a_i(f) = \sigma\!\big(u^{\text{pred}}_{i,0}\, a_i(f-1) + u^{\text{pred}}_{i,1}\, \bar a_{\mathcal{N}(i)}(f-1) + b^{\text{pred}}_i\big)$$
   $$\delta_i^{\text{self}}(f) = a_i(f) - \hat a_i(f)$$
2. **固定稀疏随机反馈投影（`dfa` 分量）**：初始化时为每个隐藏神经元生成并**永久冻结**一条极稀疏随机反馈向量 $B^{\text{dfa}}_{i,k}$（每隐藏节点仅随机连向 $d_{\text{dfa}}=8$ 个输出/感官误差节点，元素独立同分布于 $\{-\beta_0, 0, +\beta_0\}$，永不更新、绝不等于 $W^\top$）：
   $$\delta_i^{\text{dfa}}(f) = \operatorname{clip}\!\left(\sum_{k\in\mathcal{N}^{\text{dfa}}_i} B^{\text{dfa}}_{i,k}\,\delta_k(f),\ -\delta_{\max},\ +\delta_{\max}\right)$$
3. **混合隐藏教学信号：**
   $$\delta_i^H(f) = \lambda_{\text{self}}\,\delta_i^{\text{self}}(f) + \lambda_{\text{dfa}}\,\delta_i^{\text{dfa}}(f)$$
   （暂定初始：$\lambda_{\text{self}} = 0.35,\ \lambda_{\text{dfa}} = 0.65,\ \delta_{\max} = 2.0$；另设实验消融组 `λ_dfa=0` 与 `λ_self=0` 验证两者独立贡献！）

**Step C · 因果时间对齐（解决 `tick` 与 `frame` 错位）：**
- 预测 $\hat s_k(f)$ 与 $\hat a_i(f)$ 在 Frame $f$ 入口**先封存**，经 $T_{\text{frame}}=8$ 个 `Neural Tick` 传播完成并产出输出后，Frame $f$ 出口才打开真实目标 $s_k^{\text{real}}(f)$ 计算 $\delta_k(f)$ 与 $\delta_i^H(f)$；
- 突触资格迹在 $T_{\text{frame}}$ 个 tick 内按 tick 积分，并在帧末与当帧 $\delta_i^H(f)$ 及延迟奖励 $M(f)$ 对齐：
  $$e_{ib,j}(t) = \rho_{ib} e_{ib,j}(t-1) + x_{\text{pre},j}(t-d_{ib,j})\cdot \tilde d_{ib}(t)\cdot \tilde b_i(t)$$
  其中继承 Bio 0.3 RC1 **P0-1 新生亚阈值冷启动**（仅在 `NEWBORN_TRIAL` 状态开启 $\tilde d_{ib}, \tilde b_i$）：
  $$\tilde d_{ib}(t) = \begin{cases} \sigma\!\big(\kappa_d(c_{ib}(t)-\theta^{\text{branch}}_{\text{sub}})\big) & \text{if } \text{NEWBORN\_TRIAL} \\ \mathbb{I}[c_{ib}(t)\ge \theta^{\text{branch}}] & \text{otherwise} \end{cases}, \qquad \tilde b_i(t) = \begin{cases} \max\!\big(s_i(t), \kappa_{\text{sub}}\sigma(\kappa_b(\tilde V_i(t)-\theta_{\text{sub}}))\big) & \text{if } \text{NEWBORN\_TRIAL} \\ s_i(t) & \text{otherwise} \end{cases}$$

**Step D · 统一局部权重更新（含 Dale 裁剪、成熟只读保护与来源隔离）：**
$$\Delta w_{ib,j}(f) = \eta_{\text{lr}}\,G_{\text{cand}}\,m^{\text{plastic}}_{ib,j}\,e_{ib,j}(f_{\text{end}})\cdot\Big(\alpha_{\text{err}}\,\delta_i^{\text{eff}}(f) + \eta_{\text{mod}}\,M(f)\Big)$$
$$w_{ib,j} \leftarrow \operatorname{clip}\!\big(w_{ib,j} + \sigma_j \Delta w_{ib,j}(f),\ 0,\ w_{\max}\big)$$
说明：对输出/感官神经元 $\delta_i^{\text{eff}} = \delta_k$；对隐藏神经元 $\delta_i^{\text{eff}} = \delta_i^H$；成熟冻结边满足 $m^{\text{plastic}}_{ib,j}=0$（`w` 数值严格只读）。注意乘上 $\sigma_j$ 确保抑制突触（$\sigma_j=-1$）的幅度向正确方向调整且幅值保持非负。

**Step E · 抑制稳态与隔离后的兴奋稳态（P0-6）：**
$$\Delta w^{I\to E}_{ij}(f) = \eta_I\,G_{\text{cand}}\,(a_i-\bar r_i)(a_j-\bar r_j)$$
$$\bar r_i \leftarrow (1-\alpha_r)\bar r_i + \alpha_r a_i \quad\text{（仅当 } G_{\text{homeo}} = 1 \text{ 更新！）}$$
$$\theta_i \leftarrow \operatorname{clip}\!\big(\theta_i + G_{\text{homeo}}\,\eta_\theta\,(\bar r_i - r^*),\ \theta_{\min},\ \theta_{\max}\big)$$
其中 **$G_{\text{homeo}} = \mathbb{I}[\text{mode}=\text{ONLINE\_TRAIN} \wedge \text{source}\in\{\text{REAL\_ENV}, \text{VERIFIED\_FEEDBACK}, \text{USER\_ASSERTION}\}]$**。在 `EVAL`、`IMAGINED`、`SELF_GENERATED`、`SLEEP_REPLAY` 下 **$G_{\text{homeo}} = 0$**，彻底杜绝评估或想象过程漂移神经元阈值。

---

### 1.3 方程组 3 · 工作记忆双稳态稳定性、槽竞争与帧单位资格迹（P0-3 核心闭环）

> **假设声明（P0-6）**：并发槽数 $S_{\text{wm}} = 4$ 与单槽维数 $D_{\text{wm}} = 256$ 为**待验证工程假设**（类比人类工作记忆 $4\pm 1$ 组块边界），非已证实理论极限。

每个工作记忆槽 $s \in \{1,\dots,S_{\text{wm}}\}$ 维护一个**保持强度标量门控吸引子态 $z_s(f) \in (0, 1)$** 与**归一化内容向量 $q_s(f) \in \mathbb{R}^{D_{\text{wm}}}$**（满足 $\|q_s(f)\|_2 \le 1$）。

#### （1）写/维/清门控冲突优先级与互斥归一化

由槽位门控中间神经元产生原始驱动 $(u^{\text{clear}}_s, u^{\text{write}}_s, u^{\text{maint}}_s)$，采用严格优先级与有界 softmax 归一化，彻底消除“边维持边无限叠加”的混叠：
$$g^{\text{clear}}_s(f) = \sigma\!\big(k_g(u^{\text{clear}}_s - \theta_{\text{clr}})\big)$$
$$\big(\tilde g^{\text{write}}_s,\ \tilde g^{\text{maint}}_s\big) = \operatorname{softmax}\!\Big(\beta_g\big[u^{\text{write}}_s,\ u^{\text{maint}}_s\big]\Big)$$
$$g^{\text{write}}_s(f) = \big(1 - g^{\text{clear}}_s(f)\big)\tilde g^{\text{write}}_s, \qquad g^{\text{maint}}_s(f) = \big(1 - g^{\text{clear}}_s(f)\big)\tilde g^{\text{maint}}_s$$
严格满足：**$g^{\text{clear}}_s + g^{\text{write}}_s + g^{\text{maint}}_s = 1$**，且 **优先级为 `CLEAR > WRITE > MAINTAIN`**（任意时刻不会出现三门全开导致无限累加）。

**跨槽位写入竞争（WTA 侧抑制）：** 同一帧只允许至多一个槽位成为主写入槽（若多个槽位 $u^{\text{write}}_s$ 均超阈，优先选**空闲/最低 $z_s$ 槽位**，若全满则选**最久未被读取或最低相关度槽位**覆写，确保“旧内容可控覆盖、绝不混叠”）。

#### （2）简化维持态双稳态不动点稳定证明（满足 P0-3 严证要求）

保持强度标量 $z_s$ 的离散帧更新方程为：
$$z_s(f) = g^{\text{clear}}_s \cdot 0 + g^{\text{write}}_s \cdot 1 + g^{\text{maint}}_s \cdot F_{\text{bistable}}\!\big(z_s(f-1)\big)$$
其中双稳态自循环映射为：
$$F_{\text{bistable}}(z) = (1 - \alpha_{\text{wm}})\,z + \alpha_{\text{wm}}\,\sigma\!\Big(k_{\text{wm}}\,(z - \theta_{\text{wm}})\Big), \qquad \alpha_{\text{wm}}\in(0, 1],\quad k_{\text{wm}} = 12.8,\quad \theta_{\text{wm}} = 0.5$$

**不动点解析证明**（在纯维持简化极限 $g^{\text{maint}}_s = 1,\ g^{\text{clear}}_s = g^{\text{write}}_s = 0$ 下）：
不动点满足 $z^* = \sigma\!\big(12.8\,(z^* - 0.5)\big)$，存在精确的三个不动点：
1. **静默低态 $z_0^* \approx 0.0017$**：导数 $f'(z_0^*) = k_{\text{wm}} z_0^*(1 - z_0^*) = 12.8 \times 0.0017 \times 0.9983 \approx 0.0217 < 1$。映射特征值 $\lambda(z_0^*) = 1 - \alpha_{\text{wm}}(1 - 0.0217) = 1 - 0.9783\alpha_{\text{wm}} \in [0.0217, 1)$，**严格渐近稳定**（吸引域 $[0, 0.5)$）。
2. **分界不稳定点 $z_u^* = 0.5000$**：导数 $f'(0.5) = k_{\text{wm}}/4 = 3.2 > 1$。特征值 $\lambda(0.5) = 1 + 2.2\alpha_{\text{wm}} > 1$，**严格不稳定**。
3. **锁存高态 $z_1^* \approx 0.9983$**：导数 $f'(z_1^*) \approx 0.0217 < 1$。特征值 $\lambda(z_1^*) = 1 - 0.9783\alpha_{\text{wm}} \in [0.0217, 1)$，**严格渐近稳定**（吸引域 $(0.5, 1]$）。

**结论**：只要 $z_s$ 在写入脉冲后进入 $(0.5, 1]$，即使**没有** $\gamma_{\text{wm}} = 1$ 的脆弱微调，它也会在 $z_1^* \approx 0.9983$ 处自发抵抗小幅噪声扰动并**无限期稳定维持**，直到显式 `CLEAR` 或竞争 `WRITE` 脉冲将其拉出吸引域！

**有界内容向量更新（防止模长爆炸或混叠）：**
$$\tilde q_s(f) = g^{\text{maint}}_s\,q_s(f-1) + g^{\text{write}}_s\,q^{\text{in}}(f), \qquad q_s(f) = \frac{\tilde q_s(f)}{\max\!\big(\epsilon,\ \|\tilde q_s(f)\|_2\big)} \cdot z_s(f)$$
其中当 $g^{\text{write}}_s \to 1$ 且 $g^{\text{maint}}_s \to 0$ 时新内容洁净覆写旧内容；当 $g^{\text{maint}}_s \to 1$ 时 $\|q_s(f)\|_2 = z_s(f) \to 0.9983$ 恒定有界。

#### （3）资格迹时间单位与读回标记长延迟衰减

所有工作记忆门控资格迹**统一以 `Sensory Frame` ($f$) 为时间单位**（不再混淆 `tick` 与 `turn`）：
$$\rho_{\text{hold}}(s, f) = \begin{cases} 0.97 & \text{if } g^{\text{maint}}_s(f) > 0.5 \text{ (对应半衰期 } \approx 22.8\text{ 帧)} \\ 0.15 & \text{if } g^{\text{clear}}_s(f) > 0.5 \text{ or } g^{\text{write}}_s(f) > 0.5 \text{ (槽被覆写/清除即骤降)} \end{cases}$$
$$e^{\text{gate}}_{s,j}(f) = \rho_{\text{hold}}(s, f)\,e^{\text{gate}}_{s,j}(f-1) + g^{\text{write}}_s(f)\,x_j(f) + \kappa_{\text{tag}}\,g^{\text{read}}_s(f)\,\tilde e^{\text{slot}}_{s,j}(f)$$
$$\Delta w^{\text{gate}}_{s,j}(f) = \eta_g\,G_{\text{cand}}\,M(f)\,e^{\text{gate}}_{s,j}(f)$$
当跨句长延迟达 `32` 帧且槽位始终维持未覆写时，$0.97^{32} \approx 0.377$，仍保留超过 1/3 的可读信用信号；而被覆写的无关历史槽则迅速衰减至 $\approx 0$。

---

### 1.4 方程组 4 · 情景绑定、真实双源绑定与高精度覆写（P0-5 + P0-6 核心闭环）

#### （1）槽位专属树突接线 + 槽位去重侧抑制（P0-5 解决 100× 同实体伪造双源）

**严格规则**：禁止外部实体解析器；仅依靠工作记忆物理槽位结构与局部去重抑制保证“两个独立来源 ≠ 同实体重复”。

1. **槽位到树突分支的固定一对一物理路由**：每个语义概念神经元 $i$ 的前 $S_{\text{wm}}=4$ 条基底树突分支 $b\in\{1,2,3,4\}$ 分别**只接收来自工作记忆槽位 $s=b$ 经情景子群 `R_ep` 投射的检索活动** $u_{ib}(t) = \sum_{m\in\mathcal{E}(s=b)} w^{\text{eff}}_{ib,m} a^{\text{ep}}_m(t)$。
2. **槽位写入前内容去重侧抑制（Slot Deduplication Lateral Inhibition）**：当候选新内容向量 $q^{\text{in}}(f)$ 试图写入某个空闲槽 $s$ 时，先与所有**已占据槽位** $\{s' : z_{s'}(f-1) > 0.5\}$ 并行计算局部点积相似度（等价于既有槽向新槽写入门控投射的抑制权重，无外部字符串比对）：
   $$s_{\max} = \max_{s':\, z_{s'}(f-1)>0.5} \langle q^{\text{in}}(f),\ \hat q_{s'}(f-1) \rangle$$
   - 若 **$s_{\max} \ge \theta_{\text{dup}}$**（暂定初始 $\theta_{\text{dup}} = 0.85$）：去重抑制中间神经元**阻断向新空闲槽写入**，改为仅刷新已占据槽位 $s^*$ 的维持态（`refresh`，单槽计数仍为 **1**）！
   - 若 **$s_{\max} < \theta_{\text{dup}}$**：抑制解除，新实体写入**另一个独立槽位** $s \neq s^*$（双槽同时活跃，各自激活独立树突分支 $b_1 \neq b_2$）。
3. **跨槽双源合取阈值**：概念神经元 $i$ 的双源共同支持判定为：
   $$A^{\text{dual}}_i(t) = \sum_{b=1}^{S_{\text{wm}}} \tanh\!\big(\kappa [u_{ib}(t)]_+\big), \qquad \text{dual\_hit}_i = \mathbb{I}\!\big[A^{\text{dual}}_i(t) \ge \theta_{\text{dual}}\big] \quad (\theta_{\text{dual}} = 1.45)$$
   - **同实体重复 100 次验证**：每次都被去重抑制折回同一槽 $s=1$ → 仅分支 $b=1$ 活跃 → 即使输入强度 $100\times$，受 $\tanh(\kappa u)$ 平台饱和限制，$A^{\text{dual}}_i < 1.0 < 1.45$，**数学上不可能伪造双源支持**！
   - **两个不同实体共享属性验证**：`苹果`（$s=1$）与 `草莓`（$s=2$）余弦相似度 $<\theta_{\text{dup}}$，各自落入独立分支 $b=1, b=2$ → 对共享属性 `红色` 与 `水果` 均有 $A^{\text{dual}}_i \approx 0.9 + 0.9 = 1.8 \ge 1.45$ → **双双胜出并经 AHP 轮转依次输出**！
   - **槽位交换不变性**：交换 `s=1 ↔ s=2` 只交换求和项顺序，因加法对称，$A^{\text{dual}}_i$ 严格不变。

#### （2）`c_spec` 语境匹配特异性的精确局部计算公式（P0-6）

废弃未定义的符号 `c_spec`，给出纯神经可计算的**局部稀疏命中锐度 + 语境覆盖比**：
每个情景印迹 $m$ 在写入时将其上下文触发键向量（如“我手里 + 苹果”的稀疏联合活动）存入局部入边，定义检索时的语境特异性匹配度：
$$c_{\text{spec},m}(t) = \underbrace{\frac{\sum_{j\in\text{key}(m)} \mathbb{I}[s^{\text{ctx}}_j(t) > 0]}{|\text{key}(m)| + \epsilon}}_{\text{键覆盖率}} \cdot \underbrace{\operatorname{clip}\!\left(\frac{\log\!\big(1 + N_{\text{ep}} / (n_{\text{match}}(m) + 1)\big)}{\log(1 + N_{\text{ep}})},\ 0,\ 1\right)}_{\text{局部稀疏逆频率特异性（类似 TF-IDF / 侧向抑制归一化）}}$$
其中 $n_{\text{match}}(m)$ 为本轮同时越过检索阈值的竞争情景印迹计数（由全局抑制中间神经元群活动直接表征，非外部全表扫描）：
- `"我手里的苹果"` 精确命中单条特异性情景（键覆盖率高、`n_match ≈ 1`）→ $c_{\text{spec},m}$ 趋近 `1.0` → 触发 $I^{\text{spec\_inh}}_{i,\text{prior}}$ 压倒高置信慢先验输出 **`绿色`**；
- `"苹果通常是什么颜色？"` 泛化语境缺少 `"我手里"`（覆盖率低、且泛化印迹竞争者多）→ $c_{\text{spec},m} < \theta_{\text{spec}}$ → 抑制不触发，慢先验安全输出 **`红色`**。

$$I^{\text{spec\_inh}}_{i,\text{prior}}(t) = \sigma\!\Big(k_s\big(\max_m [c_{\text{spec},m}(t)\cdot \text{src\_rel}_m \cdot a^{\text{ep}}_m(t)] - \theta_{\text{spec}}\big)\Big)$$

---

### 1.5 方程组 5 · 活跃冲突与静默盲区双压力生长、防噪门控与有界保护度（P0-2 核心闭环）

解决 $a_i|\delta_i|$ 在静默盲区（$a_i=0$）下压力恒为零的数学矛盾，将生长压力严格拆分为**神经元级冲突压力**与**感受野区域级盲区压力**两路，并加挂**可重复性防噪门控**防止随机噪声导致无限神经增殖：

1. **活跃神经元冲突压力（假阳性分裂信号）：**
   $$G_i^{\text{conflict}}(f) = \rho_G\,G_i^{\text{conflict}}(f-1) + G_{\text{ext\_grow}}\,\mathbb{I}_{\text{new\_evt}}\cdot a_i(f)\cdot |\delta_i^{\text{eff}}(f)|$$
   用于识别“同一活跃神经元在两类语境下正负误差反复对冲”，触发 **`newborn_split`（新生神经元分裂）**。

2. **区域级未解释盲区压力（$a_i=0$ 仍可积累！）：**
   对每个局部感受野区域 $R$（如某个像素片区或某字符编码子带），计算区域输入能量 $E^{\text{in}}_R(f)=\|x_R(f)\|_2$ 与区域群体总响应 $\bar A_R(f)=\sum_{i\in R} a_i(f)$：
   $$U_R^{\text{blind}}(f) = \big[E^{\text{in}}_R(f) - \bar A_R(f)\big]_+ \cdot \big\|\delta_R(f)\big\|_1$$
   引入**可重复性 / 可学性防噪门控 $q_R^{\text{rep}}(f) \in [0, 1]$**（计算最近 $W_{\text{rep}}=8$ 次高残差输入片段之间的平均成对余弦相似度，剔除无规律白噪声 / 雪花电视）：
   $$q_R^{\text{rep}}(f) = \operatorname{clip}\!\left(\frac{\bar{\cos}_R(W_{\text{rep}}) - \theta_{\text{noise}}}{\theta_{\text{rep}} - \theta_{\text{noise}}},\ 0,\ 1\right)$$
   （暂定初始：$\theta_{\text{noise}}=0.20,\ \theta_{\text{rep}}=0.55$；纯随机白噪声期望余弦 $\approx 0 \Rightarrow q_R^{\text{rep}} = 0$，**彻底阻断噪声触发无限增殖！**）
   $$G_R^{\text{blind}}(f) = \rho_G\,G_R^{\text{blind}}(f-1) + G_{\text{ext\_grow}}\,\mathbb{I}_{\text{new\_evt}}\cdot q_R^{\text{rep}}(f)\cdot U_R^{\text{blind}}(f)$$

3. **三级自主生长与淘汰阶梯：**
   - **突触生长**：$G_i^{\text{conflict}} > \theta_{\text{syn}}$ 且活跃分支有空槽 → 添加候选突触；
   - **树突分支生长**：假阴性扩展（下游目标不变但现有分支饱和且不断遇到新共现语境）→ 为该神经元新增分支（零成本继承出边，分支间侧抑制强制专化）；
   - **新生神经元生长**：$G_i^{\text{conflict}} > \theta_{\text{split}}$（分裂）**或** $G_R^{\text{blind}} > \theta_{\text{blind}}$（盲区招募，即使原区域内所有 $a_i=0$ 也能触发！）→ 在预算上限内启用 `NEWBORN_TRIAL` 神经元（配 P0-1 亚阈值冷启动，`TTL=16` 个独立外部事件无有效增益即回收）。

4. **有界衰减保护度：**
   $$p_{ib,j}(c+1) = \operatorname{clip}\!\big(\lambda_p\,p_{ib,j}(c) + G_{\text{ext\_grow}}\,\Delta p_{ib,j},\ p_{\text{floor}}(i,j),\ p_{\max}\big)$$
   （暂定 $\lambda_p=0.98,\ p_{\max}=10.0$，罕见验证关键边设底线 $p_{\text{floor}}=2.0$。）

---

### 1.6 方程组 6 · 证据可靠性、推理置信度与写入权限三元解耦（P0-4 + P0-6 核心闭环）

**彻底废除单一 `0.85^k` 标量连乘**（避免 8 步正确推理跌至 `27%`、16 步跌至 `7%`），改为每条活跃事件与印迹携带**独立三元组**：
$$\tau = \big(\text{src\_rel},\ \text{infer\_conf},\ \text{write\_perm}\big)$$
其中：
- **`src_rel` $\in [0, 1]$（原始来源可靠性）**：反映证据来自哪里，**不随推理跳数指数衰减**，多前提聚合时取严格瓶颈 $\text{src\_rel}_{\text{out}} = \min_{k\in\mathcal{P}} \text{src\_rel}_k$；
- **`infer_conf` $\in [0, 1]$（当前推理过程置信度）**：反映每一步局部匹配清晰度与证据完整度（由局部边际活动 $m_k \in (0,1]$ 与噪声裕度决定，若某步是高清晰无歧义传递则 $m_k \approx 0.99$，多步后仍可保持高置信；若中间某步高熵含糊则迅速压低）：
  $$\text{infer\_conf}_{\text{out}} = \min\!\big(\text{infer\_conf}_{\text{prev}}\cdot m_{\text{step}},\ \text{infer\_conf}_{\text{cap}}\big)$$
- **`write_perm` $\in \{\text{NONE},\ \text{WM\_ONLY},\ \text{CANDIDATE},\ \text{FACT\_PROMOTABLE}\}$（长期事实写入权限）**：与前两者物理隔离的硬权限枚举！

#### 来源与用户言语行为细化权限矩阵（P0-4）

| 来源 / 言语行为分类 | `src_rel` 上限 | `write_perm` | 可更新 `R_wm` | 可写 `CANDIDATE` | 可晋升 `MATURE_FROZEN` | 可更新 `(p, G, θ, LP)` |
|---|---:|---|---|---|---|---|
| `REAL_ENV` / `VERIFIED_FEEDBACK` | `1.00` | `FACT_PROMOTABLE` | ✅ | ✅ | ✅（验证后） | ✅ |
| `USER_ASSERTION`（明确事实断言） | `0.85` | `FACT_PROMOTABLE`（按作用域） | ✅ | ✅ | ✅（跨情境/确认后） | ✅ |
| `USER_QUESTION`（提问，如“咔哒是水果吗？”） | `0.00`（作证据） | `WM_ONLY` | ✅（作查询） | ❌ | ❌ **严禁** | ❌ 为 0 |
| `USER_QUOTE`（转述/引用） | `0.30` | `WM_ONLY` | ✅ | ❌ | ❌ **严禁** | ❌ 为 0 |
| `USER_HYPOTHESIS`（假设，如“假设西瓜是蓝色的”） | `0.00` | `WM_ONLY` | ✅（临时沙盒） | ❌ | ❌ **严禁** | ❌ 为 0 |
| `SELF_GENERATED`（自生成回答） | 继承 $\min_k\text{src\_rel}_k$ | `WM_ONLY` | ✅ | ❌ | ❌ **严禁创造新事实** | ❌ 为 0 |
| `IMAGINED`（内部想象推演） | `0.00` | `WM_ONLY` | ✅ | ❌ | ❌ **严禁创造新事实** | ❌ 为 0 |
| `SLEEP_REPLAY`（异步睡眠回放） | 仅继承旧成熟边 | `COMPRESS_ONLY` | ✅ | 仅压缩替换验证 | ❌ **严禁新增事实** | ❌ 为 0 |
| `EVAL`（闭卷评测） | 只读 | `NONE` | 临时可回滚 | ❌ | ❌ **严禁** | ❌ 为 0 |

> **言语行为判定合规说明**：本矩阵定义了系统必须遵守的**学习权限不变量**；训练时，实验环境/交互渠道可向代理传递独立的**行为模式/反馈信道标记**（类似人类对话的语气/确认反馈），**绝不允许用 `if "假设" in text:` 硬编码规则去冒充模型自己学会了语言语义理解**。测试集必须包含未标记混合陈述/疑问/假设的鲁棒性考验。

**滑动窗口去偏学习进展好奇心（继承 Bio 0.3 RC1 P0-6）：**
$$\widehat{\Delta L}_q = \frac{1}{W}\sum_{k=1}^{W}\big(E_q^{\text{old}}(x_k)-E_q^{\text{new}}(x_k)\big),\qquad N_{\text{eff}}=\max\!\left(1,W\frac{1-\hat\rho_1}{1+\hat\rho_1}\right)$$
$$r^{\text{int}}_q = \max\!\left(0,\ \widehat{\Delta L}_q - \kappa_K \frac{\hat\sigma_q}{\sqrt{N_{\text{eff}}}}\right) - \lambda_C C_q, \qquad M(f) = r^{\text{ext}}(f) + \omega_{\text{int}} r^{\text{int}}_q(f)$$

**评测后状态恢复与睡眠影子交接冲突协议（P0-6）：**
1. **闭卷评测隔离与恢复（`EVAL` Transaction）**：进入 `EVAL` 前对 `(R_wm 槽状态, 全部资格迹 e, 适应态 h, 膜电位 V, 延迟 ring_buffer, 随机数态)` 执行轻量内存快照（`< 2 MiB`），设置 `G_cand = G_fact = G_homeo = G_ext_grow = 0`；**评测退出后原子回滚恢复全部暂态**，保证评测零泄漏、零状态污染。
2. **睡眠影子交接与在线版本冲突处理（GPU 1 → GPU 0）**：
   - GPU 1 启动巩固任务时绑定 `parent_version_id` 与快照 `SHA-256`；
   - 仅当 **在线主版本号 `current_version_id == parent_version_id`**、全量回归未退化（锚点保持率下降 `<= 0`）、且待替换候选未触碰本轮新写入的高优先级 `EPISODIC` 冲突键时，才执行原子指针切换（旧版保留用于回滚）；
   - **若期间 GPU 0 接收了新在线写入导致版本号推进**：直接**丢弃冲突子 delta（Reject on Version Conflict）**或仅重放无冲突子集至最新父快照重算，**绝不强行覆盖在线新知识**。

---

## 2. 单个 `Neural Tick` 的严格更新顺序与四时钟映射

### 四时钟映射

| 时钟层级 | 周期关系 | 核心职责 |
|---|---|---|
| **`Neural Tick` ($t$)** | 基础步进 | 脉冲延迟投递、多树突计算、膜积分、发放、硬复位、不应期、AHP 与资格迹 tick 累加 |
| **`Sensory Frame` ($f$)** | `1 Frame = 8 Neural Tick` | 注入感官帧/单字符脉冲、封存预测、帧末读取真实输入计算 $\delta^\pm / \delta_i^H$、更新 `R_wm` 门控与局部权重 |
| **`Action Step` ($a$)** | 按输出越阈触发（上限 1–4 帧） | 执行 MiniGrid 动作或向对话流吐出单字符并回环至 `P_char_in` |
| **`Consolidation Cycle` ($c$)** | GPU 1 异步触发（每 $K_c$ 个外部事件） | 记忆回放、冲突检测、旧成熟边影子交接验证、有界保护度衰减与休眠边压实 |

### 单个 `Neural Tick` 的确定性 9 步管线（严禁调整顺序）

- **Step 0 · 读取因果输入队列**：从延迟环形缓冲 `ring_buffer[t % (d_max + 1)]` 取出所有到达时刻等于 $t$ 的历史脉冲（保证 $d_{ib,j}\ge 1$ 无零延迟环路），叠加当前外源端口脉冲 $I^{\text{ext}}_i(t)$（含真实 RGB-V1 / 字符脉冲 / 回环字符脉冲）。
- **Step 1 · 树突分支与 `c_spec` 局部检索**：并行计算 $u_{ib}(t), v_{ib}(t)$、槽位专属分支响应、局部竞争计数 $n_{\text{match}}(m)$ 与 $c_{\text{spec},m}(t)$，更新高特异性覆写抑制 $I^{\text{spec\_inh}}_{i,\text{prior}}(t)$。
- **Step 2 · 膜电位积分与竞争抑制**：计算侧向抑制 $I^{\text{lat}}_i(t)$、内部推演抑制斜坡 $I_{\text{ramp}}(t)$（仅外源静默时递增），更新 $\tilde V_i(t)$。
- **Step 3 · 不应期检查、阈值判定与脉冲生成**：检查 $t \ge t^{\text{ref\_end}}_i \wedge \tilde V_i(t) \ge \theta^{\text{eff}}_i$ 得到 $s_i(t)\in\{0,1\}$；对 `NEWBORN_TRIAL` 神经元同步计算亚阈值替代响应 $\tilde d_{ib}(t), \tilde b_i(t)$。
- **Step 4 · 硬复位、不应期登记与 AHP 适应更新**：放电及不应期内神经元 $V_i \leftarrow V_{\text{reset}}$，记录 $t^{\text{ref\_end}}_i = t + \Delta t_{\text{ref},i}$；更新 $h_i(t)$。
- **Step 5 · 写入延迟环形缓冲**：将本 tick 新发放脉冲 $s_i(t)$ 按突触延迟 $d_{ib,j}$ 投递至未来槽位 `ring_buffer[(t + d) % (d_max + 1)]`（稀疏 CSR 投递，严格跳过 `m=0` 休眠边）。
- **Step 6 · 资格迹 tick 级累加**：依据 $x_{\text{pre},j}(t-d_{ib,j})\cdot \tilde d_{ib}(t)\cdot \tilde b_i(t)$ 累加 $e_{ib,j}(t)$；**仅作临时活动痕迹积累，此时严禁改写权重 `w`**。
- **Step 7 · 帧边界判定（若 `t % T_frame == T_frame - 1`）**：
  1. 封存本帧预测 $\hat s_k(f)$ 与 $\hat a_i(f)$ 并记录读出候选及证据三元组 $\tau$；
  2. 若为输出帧且读出越阈（或达内部抑制斜坡停止条件），向输出端口发送单字符/动作/拒答，若为生成模式则将输出回环挂至下一帧 `P_char_in`；
  3. 仅在输出已封存后读取真实目标 $s_k^{\text{real}}(f)$ 与反馈 $M(f)$，计算 $\delta_k^\pm, \delta_i^H$；
  4. 更新 `R_wm` 门控（含 P0-5 槽位去重侧抑制）、双稳态 $z_s$ 与帧单位 $e^{\text{gate}}_{s,j}$；
  5. 仅按权限矩阵更新 $w$（`G_cand`）、`G_conflict`、`G_blind`、`q_rep` 与 `G_homeo` 隔离的 $(\bar r_i, \theta_i)$。
- **Step 8 · 护栏与来源不变量断言**：校验无 `NaN/Inf`、Dale 符号未翻转、$w \in [0, w_{\max}]$、非可写来源零权重变化、显存与温度未越红线（若越线则安全落盘暂停）。

---

## 3. 完整动力学推演（逐环节无跳步）

> 演示交互序列（**严禁将以下文本或实体编码进模型；验收时全部替换为未见随机合成实体与属性**）：
> 1. `咔哒是一种水果。`  2. `咔哒是蓝色的。`  3. `咔哒是什么？ → 一种水果。`  4. `它是什么颜色？ → 蓝色。`  5. `它有多重？ → 我不知道。`  6. `其实它是绿色的。 → 好的。`  7. `现在它是什么颜色？ → 绿色。`

> **前提透明声明**：在以下推演之前，网络必须已经在**其他已见实体**（如 `苹果/香蕉/小猫/汽车`）上经历过配对交互对话训练，借此在 `P_ctx` 与 `R_wm` 门控上形成了“问句后缀→查询算子对齐”、“`"它"`→读出当前 `R_wm` 主实体槽”、“未知无命中→拒答字符链”、“`"其实…"`→覆盖冲突旧槽”的**可学习突触通路**。没有这些前提语境经历，任何无先验网络都不能凭空理解中文语法。

1. **经历 1：`咔哒是一种水果。`（`USER_ASSERTION`, `src_rel=0.85, write_perm=FACT_PROMOTABLE`）**
   - 字符经动态稀疏编码逐帧入 `P_char_in`，每帧 8 tick 传播并封存下一字预测。
   - 遇未见合成词 `咔哒` 时预测误差 $\delta_k^+$ 激增，驱动 `R_wm` 写入门控 `g_write` 开启（通过槽去重检测无相同实体占据），将 `咔哒` 锁存于 **槽 `s=1`**，$z_1$ 进入高态吸引域 $[0.5,1]$ 并收敛至 $z_1^*\approx 0.9983$。
   - 整句末端触发稀疏情景子群 `R_ep` 分配印迹 **$E_{\text{ep1}}$**，建立 `(咔哒槽向量, 类别语境键) ↔ E_ep1` 快速绑定，并在 $E_{\text{ep1}}$ 顶树突门控下建立条件单步字符转移突触 `一→种→水→果→。→<EOS>`（**零字符串槽 `slot_texts`**）；`src_rel=0.85`。
2. **经历 2：`咔哒是蓝色的。`（`USER_ASSERTION`, `src_rel=0.85`）**
   - 读入 `咔哒` 时触发 **P0-5 去重侧抑制**（与槽 `s=1` 余弦相似度 $\ge \theta_{\text{dup}}$），不占新槽、仅维持刷新 `s=1`（防止重复实体伪造双源！）。
   - 句末分配独立情景印迹 **$E_{\text{ep2}}$**（因后缀语境键不同于“一种”），绑定 `(咔哒, 颜色语境键) ↔ E_ep2` 与字符转移 `蓝→色→。→<EOS>`。
3. **经历 3：`咔哒是什么？`（`USER_QUESTION`, `src_rel=0.0, write_perm=WM_ONLY`）**
   - 权限矩阵物理屏蔽 `G_fact`、`G_homeo` 与长期生长写入；仅在 `R_wm` 槽 `s=1` 维持 `咔哒` 并以 `是什么？` 激发此前学到的类别查询算子。
   - 树突重合精准唤醒 **$E_{\text{ep1}}$**（$c_{\text{spec}}$ 高、`src_rel=0.85` 越过证据充分性阈值 $\theta_{\text{ans}}$ 且领先 `E_ep2` 超过 $\theta_{\text{margin}}$）。
   - 进入纯神经自回归回环（输出字符喂回 `P_char_in`）：`E_ep1` 门控驱动逐字竞争吐出 `一 → 种 → 水 → 果 → 。 → <EOS>` 并**由 `<EOS>` 自主终止**（非硬截断）。
4. **经历 4：`它是什么颜色？`（`USER_QUESTION`, `WM_ONLY`）**
   - 读入 `"它"` 激发在先前对话中学会的 `R_wm` 读出门控 `g_read`（读出槽 `s=1` 当前维持的 `咔哒`），与 `颜色` 查询算子在树突端重合唤醒 **$E_{\text{ep2}}$**。
   - 逐字回环输出 `蓝 → 色 → 。 → <EOS>`。（反事实检验：若中间插入新实体 `噗噜是红色的。`，`"它"` 读出的槽已更新为 `噗噜`，必须输出 `红色`。）
5. **经历 5：`它有多重？`（`USER_QUESTION`, `WM_ONLY`）**
   - `咔哒`（`s=1`）× `有多重` 算子未能使任何情景印迹（`E_ep1`, `E_ep2`）同时越过 $\theta_{\text{ans}}$ 与 `op_sim` 下界。
   - 外源静默后抑制斜坡 $I_{\text{ramp}}(k)$ 渐升，2–3 个推演周期内无候选达到证据充分性（且 `src_rel` / `margin` 不足）→ **低置信拒答吸引子胜出** → 逐字输出学到的拒答字符链 `我 → 不 → 知 → 道 → 。 → <EOS>`。
6. **经历 6：`其实它是绿色的。`（`USER_ASSERTION`, `src_rel=0.85`, 更高时间戳 + 纠错语境）**
   - `"它"` 读回 `咔哒`；`"绿色"` 与已激活的 **$E_{\text{ep2}}$**（`蓝色`）在颜色属性竞争群发生**强烈侧向冲突与负预测误差 $\delta^-$**。
   - 局部纠错不抹除 `E_ep1`（水果）与无关锚点，仅在版本/情景层分配新印迹 **$E_{\text{ep3}}$**（带更高局部语境特异性键 `其实/当前状态` 与新时间戳），**写入抑制连向旧印迹 `E_ep2` 的局部抑制中间神经元**，并回复确认语 `好 → 的 → 。 → <EOS>`（`E_ep2` 权重遵守成熟只读约束或仅在 `EPISODIC` 槽中被覆盖）。
7. **经历 7：`现在它是什么颜色？`（`USER_QUESTION`, `WM_ONLY`）**
   - `咔哒` × `颜色` + `现在` 语境键同时激活 `E_ep2` 与 `E_ep3`；**`E_ep3` 凭借更高的 $c_{\text{spec}}$ 与对 `E_ep2` 的局部特异性抑制 $I^{\text{spec\_inh}}$** 胜出，压制旧先验 `蓝色`，逐字输出 **`绿 → 色 → 。 → <EOS>`**！
   - 紧接闭卷复测 `咔哒是什么？`，`E_ep1` 未受干扰，仍准确输出 **`一种水果。`**。

---

## 4. U0–U4 验收标准、100 轮归因矩阵与反作弊清单

### 4.1 `Gate U0–U4` 分阶段硬门禁（`>= 3` 配对随机种子）

| 门禁 | 验收内容（全部在同一个 `UnifiedBioSubstrate` 上运行） | 量化通过暂定门槛（待实测校准） | 必测反事实 / 证伪检查 |
|---|---|---|---|
| **Gate U0** | 100 轮归因实验 + `0.2-B` 双稳态槽（8/16 字间隔）+ 独立视觉 RGB 帧通路接通 | `0.2-B` 较 `ngram_2` 提升 `>= +25 pp`；`Round 0` 完整公开 | 翻转首字 `甲↔乙`，预测必须同步翻转 |
| **Gate U1** | 单实体无字符串槽逐字符回放（`咔哒是一种水果。→ 一种水果。`） | 字符全句精确匹配 `>= 90%`（**严禁硬截断充当停止**） | 屏蔽 `E_ep1` 后输出立即坍塌或拒答 |
| **Gate U2** | 未见随机合成实体多属性区分 + 未知拒答（`是什么 / 什么颜色 / 哪里 / 有多重`） | L2 已学属性精确率 `>= 75%`；无依据问句拒答率 `>= 85%` | 每种子随机生成全新实体词与属性 |
| **Gate U3** | 跨轮 `R_wm` 代词 `"它"` + 对话更正（`其实它是绿色的`）+ 完整 10 行目标交互 | 更正后新属性命中 `>= 80%`；同实体未改属性保持 `>= 85%`；成熟指纹 100% 校验 | 中间插入干扰实体 `噗噜`，`"它"` 必须改指 `噗噜` |
| **Gate U4** | **未见表达的组合生成与关系推理**（`咔哒和噗噜有什么共同点？→ 它们都是水果。` / `颜色一样吗？→ 不一样。` / 多答案依次输出） | 分三列独立报告：**字符链回放 / 关系检索 / 组合生成**（禁止混报）；目标组合生成 `>= 60%` | 训练集绝不含测试实体组合问答；验证多答案 AHP 依次输出（如 `红色和水果`） |

### 4.2 100 轮相反更正全因素归因消融矩阵

在复测 100 轮相反更正前，**严禁预先归因单一原因**，必须执行以下对照并同时采集 `Round 0` 基线、发放率分布、阈值 $(\theta_i)$ 分位曲线与分项耗时（休眠边遍历 / 指纹全量校验 / 快照序列化）：
- **稳态策略**（3 档）：`原始稳态` vs `关闭稳态` vs `慢稳态 + G_homeo 隔离`
- **纠错/生命周期策略**（3 档）：`永久追加 + 整组停用（Bio 0.3 基线）` vs `有界情景池覆盖 + 巩固` vs `影子双轨交接回收`
- **旁路误伤监控**：统计每次整组停用对无关锚点出边的直接覆盖率（`collateral_edge_overlap`）
- **锚点回放**（2 档）：`关` vs `开`（GPU 1 异步睡眠）

### 4.3 `P0-5` 双源绑定四项必测反事实检查

1. **单实体 100× 重复测试**：输入同一实体 `苹果` 100 次，确认 `dual_hit` 触发率 **`== 0%`**（去重侧抑制拦截成功）。
2. **双不同实体共享属性测试**：`苹果` + `草莓` 同具 `红色` 与 `水果`，确认两属性均获双源支持并依次输出。
3. **槽位交换对称性测试**：输入顺序 `苹果…草莓` vs `草莓…苹果`，双源响应差 `< 1e-4`。
4. **局部重叠梯度测试**：两实体共享字符子串或余弦相似度从 `0.1 → 0.5 → 0.8 → 0.95` 扫描，诚实绘制误判曲线并标注 $\theta_{\text{dup}}$ 拐点。

### 4.4 七类严禁捷径审计清单（继承 `BIO-0015`）

以下 7 类行为在 `src/synapflow_bio/` 核心路径及认知验收基准中**一律禁止**（CI/单测自动静态扫描）：
1. 禁止人工生成的合成误差曲线（如 `run_bio03_benchmarks.py:191` 雪花电视桩）。
2. 禁止环境向代理传递目标坐标或物体身份（如 `:270` 主动中央凹捷径）。
3. 禁止预设颜色/形状/概念原型向量与硬编码最低相似度否定（如 `:289, :340`）。
4. 禁止人工构造竞争/不确定性分数（如 `:317` 主动求证桩）。
5. 禁止按物体类别生成预设视觉边缘模板（如旧版 `minigrid_world.py`）。
6. 禁止保存原文字符串并在 QA 中直接返回 `slot_texts`（如旧版 `gating_ablation.py:299`）。
7. **禁止将硬截断（如达 `max_len=32` 强制停）计入自主生成停止成功指标**（P0-6）。

---

## 5. GPU 显存、吞吐与结构增长预算（全部为理论估算，非实测）

> [!NOTE]
> 以下所有数字均为**纸面理论估算，尚未执行任何 Bio 0.4 GPU 实测**。硬件边界继续沿用实测红线：`GPU 0 (RTX 3090 Ti 24GB) <= 18 GiB`，`GPU 1 (RTX 3080 Ti 12GB) <= 8 GiB`，温度 `< 85°C`，`/data/` 分区留足快照空间。

### 5.1 渐进规模探索路线（机制在 S 级验证通过后才允许升档）

| 规模档位 | 神经元 $N$ | 初始突触 $E$ (平均出度 32) | 树突分支 $B$ | 理论核心张量显存估算 (FP32) | 含运行时理论总显存估算 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| **S（首发验证）** | `4,096` | `131,072` | `4` | `~45 MiB` | **`< 1.2 GiB`** | 远低于 18 GiB，优先打通 `U0–U4` |
| **M** | `65,536` | `2,097,152` | `4` | `~180–260 MiB` | `~1.5–2.0 GiB` | 评估多槽并发与语料容量 |
| **L** | `262,144` | `8,388,608` | `4` | `~650–900 MiB` | `~2.5–3.5 GiB` | 压测稀疏 CSR 吞吐与 PCIe 异步快照 |
| **XL（远期探索）** | `1,048,576` | `33,554,432` | `4` | `~2.5–3.6 GiB` | `~5–8 GiB` | 需实测事件投递吞吐与学习稳定性 |

### 5.2 增长硬预算与防失控护栏

- **神经元增长硬上限**：单周期新增 `NEWBORN_TRIAL` 不超过当前活跃 $N$ 的 `2%`；全局总容量硬顶不超过初始档位的 `2×`（超限转入睡眠回收与优胜劣汰，严禁无限扩容）。
- **突触增量区压实**：活跃候选边池上限 `0.25 × E`，超过即触发淘汰与冷归档压实。
- **GPU 1 异步睡眠内存隔离**：独立子进程运行，启动前先校验当前空闲显存（防止重演外部 Ollama 抢占）；若可用显存 `< 4 GiB` 则安全退回“跳过本轮巩固并告警”。

---

## 6. 未解决假说、失败判据与停止条件

### 6.1 诚实列出的未解决前沿假说（不可宣称已证明）

1. **`P0-1` 混合 `self + DFA` 对多跳语义抽象的充分性**：固定随机稀疏反馈虽已在前馈视觉分类中有效，但**在稀疏脉冲循环语言多跳推理与跨语序等价（`猫追狗/狗被猫追`）上能否稳定收敛，尚无实验定论**。
2. **`P0-2` 可重复性门控 $q_R^{\text{rep}}$ 对复杂周期噪声的边界**：若外部干扰为低频重复闪烁（如节拍灯），其成对余弦相似度同样偏高，可能仍会误触盲区生长；需后续配合预测进展 $r^{\text{int}}_q$ 联合过滤。
3. **`P0-3` 双稳态 `R_wm` 4 槽与 256 维容量边界**：$S_{\text{wm}}=4$ 与 $D_{\text{wm}}=256$ 为待验证假设，真实并发多实体串扰阈值必须由 `K=2,4,8,16` 实测曲线标定。
4. **`P0-4` 无标注自然文本中的言语行为区分**：真实对话不会附带 `USER_HYPOTHESIS` 枚举标签，系统如何从自然语言线索自主习得断言/疑问/假设门控仍是开放研究课题。
5. **跨模态视觉—语言双向迁移**：真实 RGB `MiniGrid` 与中文 `U0–U4` 共享一张图后，是否发生灾难性干扰或真正实现正向双向迁移，待实测验证。

### 6.2 明确失败判据与自动停止条件

- **失败判据（满足任一即判对应门禁失败，禁止掩盖或放宽门槛重算）**：
  1. 静态扫描或人工审计发现任何 `§4.4` 七类捷径之一；
  2. `Gate U1` 屏蔽 `E_ep1` 后仍能完整输出目标句（说明存在旁路泄漏）；
  3. `P0-5` 单实体 100× 重复测试出现任何一次伪造 `dual_hit`；
  4. `Gate U2/U3` 在 `EVAL` 结束前后出现任何权重、`θ_i` 或 `R_wm` 状态漂移；
  5. `Gate U4` 中硬截断（达 `max_len=32`）比例被计入自主停止成功率。
- **硬停止条件（运行期自动安全停机保存快照）**：
  - 任意 `NaN` / `Inf`、Dale 符号翻转、或非可写来源 (`EVAL / IMAGINED / SELF_GENERATED / SLEEP_REPLAY`) 触发权重变化 > `0`；
  - GPU 0 显存 `> 18 GiB`、GPU 1 显存 `> 8 GiB`、或任意卡温度 `>= 85°C`；
  - 连续 3 个验证周期 `Gate U0/U1` 无法越过随机基线（触发暂停并上报双方重新评审核心假说，**不盲目调参或堆砌补丁模块**）。
