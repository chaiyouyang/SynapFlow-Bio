# Yanzyn · 衍

**简体中文** · [English](README.en.md)　|　[实验报告](docs/Bio056-R3.md) · [逐题数据](results/bio_0.5.6/R3/) · [复核脚本](scripts/verify_yanzyn_r3.py) · [许可证](LICENSE)

Yanzyn 研究一个问题。读入新信息时，循环神经网络怎样保留先前的内容，并在被问到时准确说出来？

**当前实验为 0.5.6-R3。** 我们用英文字符训练模型，让它读两个临时名字，再根据问题复述其中一个。模型在熟悉表达的重新组合上表现较好，遇到全新表达时仍会频繁出错。

## 一道题怎样变成四道题

```text
dax met miv through the woods. The first was  → dax
dax met miv through the woods. The second was → miv
miv met dax through the woods. The first was  → miv
miv met dax through the woods. The second was → dax
```

箭头后是目标答案。评测程序只给出左侧提示和回答起点。模型连续生成四个字符，前三个字符拼对名字算单题正确。把两个名字互换再问一次，四题都对才算整组通过。这能排除只复述最近名字的策略，但[位置复制规则](scripts/eval_bio056_r2.py)仍能解出大部分测试。这个任务测的是受控复述，不能证明语义理解或自由对话能力。

## 0.5.6-R3 的结果

每个条件使用 384 对名字，以下为三个种子的均值。各组总参数约 121 万。底座从零训练 2,500 步后冻结，读出头再训练 1,000 步。主对照使用相同结构的 S2 读出头，绝对位置编码是事后补测。

| 指标 | Yanzyn | Transformer · RoPE | Transformer · 绝对位置 |
|---|---:|---:|---:|
| 熟悉成分重组，单题 | **70.64%** | 3.26% | 8.22% |
| 熟悉成分重组，四问全对 | **28.56%** | 0% | 0% |
| 句首、动词和问法全新，单题 | **3.58%** | 0.43% | 1.50% |
| 英文小说留出集 BPC，越低越好 | 2.600 | 2.739 | **2.415** |
| 底座训练每种子耗时，RTX 3090 Ti | 320.4 秒 | 11.46 秒 | **10.09 秒** |

不同任务的优势不同。Transformer 在当前 GPU 实现下训练更快，绝对位置版本对小说字符的预测也更准。训练步数相同，计算量和优化方法仍有差异。S2 源于本项目，双方均未做端到端微调。详见[全部 11 项测试、注意力读出对照与局限](docs/Bio056-R3.md)。

## 记忆怎样工作

1. [两层循环网络](scripts/bio054_train.py)逐字符更新状态。底座 D 通过局部时间迹学习。
2. [八个记忆槽](scripts/bio056.py)分别学习每个字符应写入多少信息。累积量按写入总量归一化，不对旧内容施加额外的指数衰减。
3. 开始回答时停止写入。S2 根据问题和槽内信息生成下一个字符，随后用自己的输出继续生成。记忆只在当前样本内保留。

## 不用 GPU 复核结果

在仓库根目录运行下列命令。Python 3.11 以上版本只需标准库。

```bash
python scripts/verify_yanzyn_r3.py
```

脚本从压缩的逐题输出重新计算单题和整组正确率，并检查任务数据流校验值。每个种子的原始比例为 0 到 1，汇总表按百分比保存。仓库包含脚本和评测结果，不包含训练书籍、模型权重或优化器快照。

## 研究记录

| 轮次 | 研究问题 | 数据 |
|---|---|---|
| [0.5.6-R3](docs/Bio056-R3.md) | 相近规模和相同步数下，循环网络与 Transformer 表现如何？ | [对照结果](results/bio_0.5.6/R3/) |
| [0.5.6-R2](docs/Bio056-R2.md) | 换动词、句首或问法后还能复述吗？ | [泛化测试](results/bio_0.5.6/R2/) |
| [0.5.6-R1](docs/Bio056.md) | 记忆保护、选择性写入、表达计划和独立生成分别有什么作用？ | [消融实验](results/bio_0.5.6/R1/) |
| [0.5.5-R2](docs/Bio055-R2.md) · [R1](docs/Bio055-readout.md) | 哪一步开始读不出第一个名字？ | [记忆追踪](results/bio_0.5.5/) |
| [0.5.4](docs/Bio054-Codex-evaluation.md) | 隐藏状态中可读的信息能否变成答案？ | [评估选集](results/bio_0.5.4/) |
| [0.5.3](docs/Bio053.md) · [0.5.2](docs/Bio052-delay.md) | 如何测量延迟记忆和英文回答？ | [0.5.3](results/bio_0.5.3/) · [0.5.2](results/bio_0.5.2/) |

Yanzyn 原名 SynapFlow Bio，早期算法名为 SynapGenesis。历史论文、实验编号及 Python 导入路径 `synapflow_bio` 保持原样。[早期实验与复现说明](https://github.com/chaiyouyang/Yanzyn/blob/bd8870a/README.md) · [论文](docs/papers/) · [E2 基准勘误](docs/papers/BIO-R04.md) · [AGPL-3.0](LICENSE)
