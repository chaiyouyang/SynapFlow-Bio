# Yanzyn · 衍

[简体中文](README.md) · **English**　|　[Report](docs/Bio056-R3.md) · [Predictions](results/bio_0.5.6/R3/) · [Verification](scripts/verify_yanzyn_r3.py) · [License](LICENSE)

How can a recurrent network retain earlier information as new input arrives, then recall the right detail when asked? Yanzyn studies this question with English character sequences.

**Current experiment · 0.5.6-R3** tests whether a network can repeat one of two invented names. It handles new combinations of familiar phrases much better than entirely new wording.

## One pair, four questions

```text
dax met miv through the woods. The first was  → dax
dax met miv through the woods. The second was → miv
miv met dax through the woods. The first was  → miv
miv met dax through the woods. The second was → dax
```

The arrows show reference answers. The model receives only the prompt and a signal to start answering. It generates four characters. The first three must spell the target name exactly. A quartet passes only when the model gets both questions right in both orders. This rules out always copying the last name. A [word-position heuristic](scripts/eval_bio056_r2.py) still solves most conditions, so the task provides limited evidence about semantic understanding and does not establish conversational ability.

## Results from 0.5.6-R3

Each condition uses 384 name pairs. Scores are means over three seeds. Each model has about 1.21 million parameters. We trained each backbone from scratch for 2,500 steps, froze it, then trained a readout for 1,000 steps. The models below use the same S2 readout architecture. Absolute positions were a post-hoc sensitivity check.

| Metric | Yanzyn | Transformer · RoPE | Transformer · absolute |
|---|---:|---:|---:|
| Held-out combinations, exact name | **70.64%** | 3.26% | 8.22% |
| Held-out combinations, all four correct | **28.56%** | 0% | 0% |
| New prefix, verb and question, exact name | **3.58%** | 0.43% | 1.50% |
| Held-out English fiction, bits per character ↓ | 2.600 | 2.739 | **2.415** |
| Backbone training per seed on RTX 3090 Ti | 320.4 s | 11.46 s | **10.09 s** |

The Transformers trained faster in this implementation. The absolute-position model also predicted prose more accurately. Equal step counts do not equalize compute or learning algorithms. S2 was developed for Yanzyn, and neither backbone was fine-tuned end to end on this task. See the [full report in Chinese](docs/Bio056-R3.md) for all 11 conditions, an attention readout control and limitations.

## How memory works

1. A [two-layer recurrent network](scripts/bio054_train.py) updates its state one character at a time. Backbone D uses local temporal traces during training.
2. [Eight memory slots](scripts/bio056.py) learn how strongly to write each input. Each slot normalizes accumulated values by total write strength without additional exponential decay.
3. Writes stop when the answer begins. S2 reads the slots and current context, emits a character and feeds it back to generate the next one. Memory resets between examples.

## Verify scores without a GPU

Run this from the repository root with Python 3.11 or later. Only the standard library is required.

```bash
python scripts/verify_yanzyn_r3.py
```

The script recomputes exact-name and quartet accuracy from compressed predictions and checks task-stream hashes. Per-seed scores use fractions and aggregate files use percentages. This repository includes evaluation data and scripts. Training books, model weights and optimizer snapshots are excluded.

## Experiment history

| Round | Question | Data |
|---|---|---|
| [0.5.6-R3](docs/Bio056-R3.md) | How do matched recurrent and Transformer models compare? | [Comparison](results/bio_0.5.6/R3/) |
| [0.5.6-R2](docs/Bio056-R2.md) | Does recall transfer to new wording? | [Transfer](results/bio_0.5.6/R2/) |
| [0.5.6-R1](docs/Bio056.md) | Which memory and generation mechanisms help? | [Ablations](results/bio_0.5.6/R1/) |
| [0.5.5-R2](docs/Bio055-R2.md) · [R1](docs/Bio055-readout.md) | When does the first name become harder to recover? | [Probes](results/bio_0.5.5/) |
| [0.5.4](docs/Bio054-Codex-evaluation.md) | Can the model express information present in its hidden state? | [Selected evaluations](results/bio_0.5.4/) |
| [0.5.3](docs/Bio053.md) · [0.5.2](docs/Bio052-delay.md) | How can we measure delayed recall and English responses? | [0.5.3](results/bio_0.5.3/) · [0.5.2](results/bio_0.5.2/) |

Yanzyn was previously called SynapFlow Bio. Early work used the name SynapGenesis. Historical papers, experiment identifiers and the Python import path `synapflow_bio` retain their original names. [Earlier experiments and setup](https://github.com/chaiyouyang/Yanzyn/blob/bd8870a/README.en.md) · [Papers](docs/papers/) · [E2 benchmark correction](docs/papers/BIO-R04.md) · [AGPL-3.0](LICENSE)
