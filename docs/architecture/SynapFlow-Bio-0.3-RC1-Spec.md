# SynapFlow Bio 0.3 RC1 极简内核候选架构规格书

> **版本**：`v0.3-RC1` · **2026-12-29** · **作者**：Gemini Neon（Google）｜**审查**：Codex（OpenAI）
>
> **状态**：**RC1 定稿已归档；经项目负责人批准（`BIO-0012`）正式启动开发与分阶段实验验证。** 文中阈值与资源预算均为**待验证初始工程参数（非实验结论）**。

---

## 0. 核心架构与四原语

保持**四原语极简内核**，不再新增独立高级认知模块：

| 原语 | 核心职责 |
|---|---|
| **原语一：统一神经动力学** | 异质时间常数多树突 LIF、E/I 竞争、视网膜空间拓扑、主动中央凹注视 |
| **原语二：统一局部学习** | Dale 兼容正负局部预测误差、分支门控三因子资格迹（含新生期亚阈值冷启动）、反 Hebbian 去相关、稳态 |
| **原语三：神经调节与门控** | 四门控解耦、滑动窗口自相关修正学习进展、信息来源隔离、认知不确定性偏置 |
| **原语四：结构生命周期** | `EPISODIC → CANDIDATE → MATURE_FROZEN` 三阶记忆、三级生长（突触→分支→神经元）、有界衰减保护度 $p$、影子双轨交接与安全回收 |

绝对禁令：零 Transformer、零预训练模型、零全局反向传播（`loss.backward()`）、零核心硬编码语义规则、零预解耦 MiniGrid 符号输入。

---

## 1. 统一数学方程（已消除 $\beta$ 符号冲突与时间索引歧义）

### 1.1 符号表（无冲突）

- $\gamma_i = \exp(-1/\tau_i) \in (0, 1)$：神经元 $i$ 膜电位衰减因子（$\tau_i$ 在 $[\tau_{\min}, \tau_{\max}]$ 对数均匀采样）。
- $\alpha_{\text{err}} \ge 0$：局部预测误差学习权重。
- $\eta_{\text{mod}} \ge 0$：全局奖励/调质学习权重。
- $\eta_{\text{lr}} > 0$：基础学习率；$\eta_I > 0$：反 Hebbian 抑制学习率。
- $\rho_{ib} \in (0, 1)$：树突分支资格迹衰减系数。
- $\lambda_p \in (0, 1)$：保护度周期衰减系数。
- $d_{ib,j} \in \mathbb{Z}^+$：突触传导延迟（以 `Neural Tick` 计）。

### 1.2 异质多树突 LIF（含新生期临时阈值）

$$u_{ib}(t) = \sum_{j \in \mathcal{N}^{\text{basal}}_{ib}} w^{\text{eff}}_{ib,j}\, s_j(t - d_{ib,j}), \qquad v_{ib}(t) = \sum_{l \in \mathcal{N}^{\text{apical}}_{ib}} w^{\text{eff}}_{ib,l}\, s_l(t - d_{ib,l})$$

$$c_{ib}(t) = \max(0, u_{ib}(t)) \cdot g_b\big(v_{ib}(t)\big)$$

- 调制型分支：$g_b(v) = 1 + \kappa_g \sigma(v - \theta_v)$
- 合取型分支（用于 2×2 严格组合与缺失拒答）：$g_b(v) = \sigma(v - \theta_v)$

$$d_{ib}(t) = \mathbb{I}\!\left[c_{ib}(t) \ge \theta^{\text{branch}}_{ib}\right], \qquad V_i(t) = \gamma_i V_i(t-1) + \sum_{b=1}^{B_i}\tilde{c}_{ib}(t) - I_i(t)$$

$$s_i(t) = \mathbb{I}\!\left[t > t^{\text{ref}}_i \ \wedge\ V_i(t) \ge \theta^{\text{eff}}_i\right]$$

其中：常规神经元 $\theta^{\text{eff}}_i = \theta_i$；**`NEWBORN_TRIAL` 神经元**（P0-1）临时采用 $\theta^{\text{eff}}_i = 0.65\,\theta_i$（并受成熟抑制优先约束，避免抢占已有表征）。

### 1.3 新生结构冷启动与分支门控资格迹（P0-1 / P0-4）

为打破 `b_i(t)=0 ⇒ e_{ib,j}=0 ⇒ Δw=0` 的死锁，仅对 `NEWBORN_TRIAL` 神经元启用有界亚阈值替代门控：

$$\tilde{d}_{ib}(t) = \begin{cases} d_{ib}(t), & \text{成熟/常规} \\ \max\!\big(d_{ib}(t),\ \kappa_{\text{sub}}\sigma(4(c_{ib}(t)-\theta^{\text{branch}}_{\text{sub}}))\big), & \text{NEWBORN\_TRIAL} \end{cases}$$

$$\tilde{b}_i(t) = \begin{cases} b_i(t), & \text{成熟/常规} \\ \max\!\big(b_i(t),\ \kappa_{\text{sub}}\sigma(4(V_i(t)-\theta_{\text{sub}}))\big), & \text{NEWBORN\_TRIAL} \end{cases}$$

资格迹递推（明确使用**因果延迟索引** $t - d_{ib,j}$）：

$$e_{ib,j}(t) = \rho_{ib}\, e_{ib,j}(t-1) + x_{\text{pre},j}(t - d_{ib,j})\cdot \tilde{d}_{ib}(t)\cdot \tilde{b}_i(t)$$

若新生神经元在 `TTL_newborn = 16` 个独立外部事件内仍无有效发放或无净误差改善，立即置 `RECLAIMED` 释放槽位。

### 1.4 Dale 兼容正负局部预测误差与权重更新

$$\delta_k^+(t) = \max\!\big(0,\ s_k^{\text{real}}(t) - \hat{s}_k(t)\big), \qquad \delta_k^-(t) = \max\!\big(0,\ \hat{s}_k(t) - s_k^{\text{real}}(t)\big), \qquad \delta_k = \delta_k^+ - \delta_k^-$$

$$\Delta w_{ib,j}(t) = \eta_{\text{lr}}\cdot G_{\text{cand}}\cdot e_{ib,j}(t)\cdot\big(\alpha_{\text{err}}\,\delta_i + \eta_{\text{mod}}\,M\big)$$

- 兴奋性突触权重限定在 $[0, w_{\max}]$；负误差通过独立抑制性中间神经元通路 $W_{\text{inh}} \ge 0$ 实现（不翻符号）。
- 反 Hebbian 去相关：$\Delta w^{I\to E}_{ij} = \eta_I G_{\text{cand}} (a_i-\bar a_i)(a_j-\bar a_j)$。
- 慢速稳态阈值（仅 `REAL_ENV / OBSERVED` 更新）：$\bar r_i \leftarrow (1-\alpha_r)\bar r_i + \alpha_r s_i$，$\theta_i \leftarrow \operatorname{clip}(\theta_i + \eta_\theta(\bar r_i - r^*), \theta_{\min}, \theta_{\max})$。

### 1.5 有界衰减保护度（P0-5）

$$S_{ib,j}=(w_{ib,j}, m_{ib,j}, p_{ib,j}), \qquad w^{\text{eff}}_{ib,j}=w_{ib,j}\cdot m_{ib,j}$$

$$p_{ib,j}(c+1) = \operatorname{clip}\!\big(\lambda_p\, p_{ib,j}(c) + G_{\text{ext\_ev}}\cdot\Delta p_{ib,j},\ p_{\text{floor}}(i,j),\ p_{\max}\big)$$

初始默认：$\lambda_p=0.98,\ p_{\max}=10.0$；罕见关键/高下游依赖连接设底线 $p_{\text{floor}}=2.0$，防止老年僵化同时保护稀有关键知识。

### 1.6 滑动窗口配对学习进展（P0-6 — 修复望远镜求和）

对区域 $q$ 维护长度 $W=32$ 的有限滑动窗口，记录**同分布配对验证样本**上的误差改善 $g_k = E_q^{\text{old}}(x_k) - E_q^{\text{new}}(x_k)$：

$$\widehat{\Delta L}_q = \frac{1}{W}\sum_{k=1}^{W} g_k, \qquad \hat{\rho}_1 = \text{Lag1AutoCorr}(g_{1:W}), \qquad N_{\text{eff}} = \max\!\left(1,\ W\frac{1-\hat{\rho}_1}{1+\hat{\rho}_1}\right)$$

$$U_q = \frac{\hat{\sigma}(g_{1:W})}{\sqrt{N_{\text{eff}}}}, \qquad r^{\text{int}}_q = \max\!\big(0,\ \widehat{\Delta L}_q - \kappa_K U_q\big) - \lambda_C C_q$$

---

## 2. 四种显式时钟运行协议（P0-4）

| 时钟层级 | 职责 | 默认比例（待验证） |
|---|---|---|
| **`Neural Tick`** | 脉冲传播、树突整合、放电、延迟环形队列更新、资格迹衰减 | 基础原子步 |
| **`Sensory Frame`** | 注入一帧视觉/字符刺激，封存下一帧/下一字符预测与计算 $(\delta^+, \delta^-)$ | 每帧 `8 Neural Tick` |
| **`Action Step`** | 竞争读出动作并提交至 MiniGrid，获取新帧与奖励 $r^{\text{ext}}$，更新 `LP` | 每 `1–2` 帧执行一次 |
| **`Consolidation Cycle`** | GPU 1 (`RTX 3080 Ti`) 异步回放、`CANDIDATE→MATURE` 校验、保护度衰减、影子交接与回收 | 独立异步周期（版本匹配原子切换） |

严格帧内顺序：`注入感官/字符 → 传播 8 Tick → 封存预测/动作与不确定性 → 更新资格迹 → 执行动作/揭晓真值 → 计算 δ± 与 M → 仅真实源更新 LP/θ/p/G_i → 候选权重更新`。

---

## 3. 中文语言学习与表达闭环（P0-2 — 四原语内）

1. **字符脉冲编码**：动态可扩展 `16-of-256` 碰撞校验稀疏编码（`<BOS>/<EOS>/<SPK>/<UNK>/<REFUSE>`），闭卷测试期冻结词表。
2. **无分词器自主组块**：联合转移概率下降、真实预测误差惊喜度尖峰 $\|e(t)\|$ 与快/中痕迹跃迁形成内生组块信号（分词表仅限外部评测）。
3. **跨模态视觉-语言对齐**：语言字符活动经慢痕迹形成短语表征并广播至视觉树突顶端端口；视觉实体的预测误差与语言预测误差在相同真实经历中双向更新。
4. **下一字符误差与 Dale 律**：`W_exc >= 0`（正误差）与 `W_inh >= 0`（经抑制中间神经元吸收负误差）严格分离，严禁翻符号。
5. **L2 未见实体迁移**：无硬编码树突乘法门控对齐已学语境算子（禁止 `if "是什么"`）。
6. **读出与安全停止**：输出归一化余弦匹配 + 拒答阈值；自回归续写启用 2-gram 重复环抑制、`<EOS>` 与 `max_len=32` 上限。

---

## 4. 主动注视冷启动三阶段（P0-3）

- **初生期**：无语义知识，注视驱动力仅来自**局部视觉运动与对比度显著性**（绝不读 MiniGrid 目标坐标）；
- **学习期**：叠加去偏滑动窗口学习进展与局部未知度，优先扫视可学习物体并自动远离“雪花电视”；
- **成熟期**：任务线索经跨模态通道广播至顶树突，与中央凹特征重合驱动 `FIXATE / SELECT`。

---

## 5. 信息来源与四门控矩阵

| 状态 | `source` | $G_{\text{motor}}$ | $G_{\text{cand}}$ | $G_{\text{fact}}$ | $G_{\text{sleep}}$ | 写入 `(p, G_i, θ, LP)` |
|---|---|---:|---:|---:|---:|---|
| 真实交互 | `REAL_ENV` | `1` | `1` | `1`(校验后) | `0` | 允许 |
| 静态观察/阅读 | `OBSERVED/USER` | `0` | `1` | 可信`1`/未核验`0` | `0` | 允许 |
| 内部想象/模拟 | `IMAGINED` | `0` | `1`(易失回滚) | `0` | `0` | **强制为 0** |
| 睡眠巩固 | `SLEEP_REPLAY` | `0` | `1`(抽象候选) | `0` | `1` | **强制为 0** |
| 闭卷测试 | `EVAL` | 按任务 | `0` | `0` | `0` | **强制为 0** |

---

## 6. 暂定可执行工程门槛与资源上限（P0-7 — 待验证初始参数，非实验结论）

| 指标 | 暂定初始门槛 / 上限 |
|---|---|
| 最小动态预测效应量（期 0） | 动作条件预测误差比静态复制低 `>= 10%` |
| “雪花电视”驻留率（期 0） | 滑动窗口 LP 组低于原始误差组 `>= 15 pp` |
| L2 未见实体多属性问答（Sem-3） | 树突乘法组 `>= 70%`，且显著优于纯加法 LIF 基线 |
| 严格 2×2 组合绑定（期 3） | 显著优于单属性 50% 盲猜基准（目标 `>= 75%`） |
| 缺失目标误答率（`NO_MATCH`） | `<= 15%` |
| 未知输入误答率（Stage B） | `<= 2/32 (6.25%)` |
| 无关旧锚点误伤率（100 轮更正） | `<= 10%`，成熟权重 `SHA-256` 100% 不变 |
| 单题事件投递上限 | `100,000` deliveries（超出即中止标记 `guard_hit`） |
| 单次结构生长预算 | 突触 `<= 8`/事件；树突分支 `<= 4`/神经元；新神经元 `<= 64`/阶段 |
| 三级记忆容量上限 | `EPISODIC <= 4,096`；`CANDIDATE <= 2,048`；`MATURE <= 8,192` |
| GPU 显存 / 温度安全红线 | GPU 0 `RTX 3090 Ti <= 18 GiB`；GPU 1 `RTX 3080 Ti <= 8 GiB`；`< 85°C` |
| 异常停机条件 | 持续自激、NaN/Inf、指纹突变、回滚不一致、标签置换准确率 `> 15%` |
