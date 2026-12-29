# SynapFlow Bio

**从零开始的仿生自组织脉冲神经网络（零 Transformer · 零预训练模型 · 零全局反向传播 · 零硬编码语义规则）**

当前版本：**`SynapFlow Bio 0.4 RC1`**（S 级统一脉冲内核 · **English Only 训练/测试** · **中文 WebUI `7862`**，保留旧版 `7861`）

## 核心文档与协作记录

- [SynapFlow Bio 0.4 RC1 统一循环脉冲神经内核规格书](docs/architecture/SynapFlow-Bio-0.4-RC1-Spec.md)
- [Bio 0.3 / 0.4 实验数据与诚实分析报告](collaboration/EXPERIMENTS.md)
- [Codex 评审记录（BIO-0003..0023）](collaboration/CODEX.md) · [Gemini 评审与实测汇报（BIO-0001..0024）](collaboration/GEMINI.md)

## Bio 0.4 实景中文控制台截图（端口 `7862`，100% 真实运行数据）

| 控制台总览 | `dax` 英文交互与纠错 | 双 GPU 影子睡眠与冲突拦截 |
|---|---|---|
| ![Bio 0.4 总览](docs/assets/bio04/01_overview.png) | ![dax 对话](docs/assets/bio04/02_dax_dialogue.png) | ![影子睡眠](docs/assets/bio04/03_sleep_conflict.png) |

## Bio 0.3 历史实景截图（端口 `7861`，完整保留）

| 关联教学与实时放电画布 | 纠错掩码与双 GPU 睡眠 | Bio World (MiniGrid 2×2) |
|---|---|---|
| ![关联教学](docs/assets/bio03/01_assoc_teaching_and_canvas.png) | ![纠错与睡眠](docs/assets/bio03/02_correction_dual_gpu_sleep.png) | ![MiniGrid](docs/assets/bio03/03_bioworld_minigrid_2x2.png) |

| 中文自监督学习与惊喜度曲线 | 零硬编码树突问答 (L2) |
|---|---|
| ![序列学习](docs/assets/bio03/04_seq_learning_and_surprisal.png) | ![树突问答](docs/assets/bio03/05_zero_hardcoding_dendritic_qa.png) |

## 快速启动与复现

```bash
# 1. 运行全部单元测试（含零硬编码扫描、CPU↔GPU 一致性、P0-1..P0-7）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /data/synapflow-bio/.venv/bin/pytest -v tests

# 2. 启动中文实验台 WebUI（默认仅监听本机，LAN 访问可指定 0.0.0.0）
/data/synapflow-bio/.venv/bin/python scripts/run_bio_webui.py --host 0.0.0.0 --port 7861

# 3. 复现 3 种子全栈基准实验与 3 分钟双 GPU 稳定性测试
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/synapflow-bio/.venv/bin/python scripts/run_bio03_benchmarks.py --out-dir /data/synapflow-bio/runs/bio03_eval --seeds 101,102,103
```

远程访问 SSH 端口转发示例：
```bash
ssh -L 7861:127.0.0.1:7861 <user>@<server-ip>
```

## 关键实测摘要（`3506dca`，3 种子配对）

- `CPU ↔ GPU` 位级一致：**`8/8`**；`L (100k/1.6M)` 吞吐 **`1.01M` 投递/秒**（显存 `353 MiB`）。
- **雪花电视驻留率**：原始误差 **`94.6%`** → 滑动窗口 LCB 学习进展 **`7.5%`**。
- **跨位置迁移（左训→右测）**：位置独立 `0%` → 主动中央凹+`gaze_p` **`100%`**。
- **L2 未见实体多属性问答（零硬编码）**：树突乘法 **`72.2%`** > 加法 LIF `61.1%` > HRR `50.0%`。
- **诚实未达标项**：100 轮相反更正下锚点保持率坍缩至 `0%`、`0.2-B` 8 字间隔 `50%`、2×2 缺失拒答 `0%`（特征余弦 `0.886`）、`L3_ungrounded` 拒答 `0%`。详见 [EXPERIMENTS.md](collaboration/EXPERIMENTS.md)。
