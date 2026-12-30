# SynapFlow Bio

[简体中文](README.md) | **English**

SynapFlow Bio is a recurrent spiking neural network trained from scratch. We call its learning algorithm **SynapGenesis**. Our research asks whether local synaptic updates can teach the network to predict English characters, retain information through distractions, and generate new sequences from its own spikes.

**Bio 0.4.2 · SynapGenesis · Scale S** · [Bio 0.4.2 Data](results/bio_0.4.2/) · [Implementation](src/synapflow_bio/bio042/substrate.py) · [Reproduce Bio 0.4.2](#reproduce-bio-042) · [Development log](collaboration/PROGRESS.md)

> **Latest milestone**: Under the strict 4,096-neuron / 131,072-synapse budget with no pretrained weights, Transformer, BPTT, string assembly, or EOS suppression, Bio 0.4.2 completed `P0-1..P0-5`: `P0-1` confirmed the `<EOS>` ID tie-break bias (`tie_sel 1.000 → 0.098`), `P0-3` raised equal-budget `k=8` population coding to **91.7%** on balanced 12-pair mapping, and `P0-5` achieved **100% exact generation on `L1–L5` (including `'a' → ' cat'`)** plus the first spike-only **`'a cat' → ' is red.' (eos)`** exact match (`L6 seed=303`, 8/8 chars, autonomous stop). **`L6` reliability (`1/3`), `L7` multi-sentence (`0/3`, `ctx_sep_cos=0.967`), and `P0-2` autonomous gating (`0.528`) remain unsolved.**

## Research progress

| Stage | Research question | Current evidence |
|---|---|---|
| **Bio 0.4.1 `M0`** | Does each spike arrive once at the specified delay? Does E/I calibration stop collapse? | ✅ Pass (`5c78e1d`, `E=0.0236, cos=0.249`) |
| **Bio 0.4.2 `P0-1`** | How much of M3's premature `<EOS>` stop came from lowest-ID tie-breaking? | ✅ Confirmed & fixed (`2c77e0a`, `tie_sel 1.000 → 0.098`, `mean_len 1.21 → 10.76`) |
| **Bio 0.4.2 `P0-3`** | How do equal-budget population coding (`k=1,4,8`), lateral WTA, and homeostasis affect ties? | ✅ Done (`f01d8fa`, `eq_k8_pop_homeo bal=0.917, tie=0.111`; `WTA+homeo` shows negative interaction) |
| **Bio 0.4.2 `P0-4`** | Does learning hold on balanced targets, 5 seeds, splits, and real growth ablations? | ✅ Done (`2803e0b`, `hybrid_growth intact=0.658`, `silence=0.000`, `cut_ctx=0.058`, `no_growth=0.567`; param-matched static control pending) |
| **Bio 0.4.2 `P0-2`** | Can a fixed 4-action on-policy PBWM gate learn random-cue retention? | ❌ Fail (`45483c6`, `lowdim=0.528 / frozen=0.523 / shuffled_M=0.514`; `0.25^17` exploration deadlock) |
| **Bio 0.4.2 `P0-5`** | Can the network generate English sequences `L1–L7` purely from spikes? | ⚠️ Partial breakthrough (`L1–L3/L5 3/3`, `L4 v1=3/3`, **`L6 1/3` `'a cat' → ' is red.' (eos)`**; `L7 0/3`) |

Scale S starts with **4,096 neurons and 131,072 synapses**. Scaling and the earlier U3/U4 dialogue tests are on hold while we evaluate learning. Structural growth, long-term memory, and asynchronous consolidation during online operation remain research goals.

## How SynapGenesis works

Language experiments use English only, preserving case, spaces, and punctuation. The network starts with random connections and uses no pretrained weights, Transformer, or backpropagation through time (BPTT).

```text
Character → Sparse code → Recurrent network → Output spike counts → Next character
              ↑                  │                                       │
              │                  └─ Track eligibility during training    │
              └──────────────────── Feed back during generation ─────────┘
```

### 1. Encoding characters

The [character codec](src/synapflow_bio/bio041/char_codec.py) covers 95 printable ASCII characters and six special symbols. A fixed mapping activates eight of 128 input channels per symbol. Each frame spans eight neural time steps (ticks) by default.

### 2. Spike propagation and excitation–inhibition balance

Each synapse has a delay of one to four ticks. The kernel reads the corresponding presynaptic spike from `spike_hist` and sums excitatory and inhibitory currents separately. A leaky integrate-and-fire (LIF) neuron spikes when its membrane potential reaches threshold, resets, and enters a refractory period. An adaptation current temporarily reduces the likelihood of firing again.

Weight initialization can account for each neuron's actual number of incoming connections. M0 compares two excitatory/inhibitory (E/I) population ratios across inhibitory gains and input strengths. The kernel currently sums currents by destination neuron. Semantic binding through independent dendritic branches remains unverified.

### 3. Learning at each synapse

A decaying **eligibility trace** records recent input and how close the postsynaptic neuron came to firing. Both propagation and the trace use the same delayed spikes.

The network saves the frame's spike counts and traces before computing the output error from the target character. Hidden neurons can use deviations from their recent average activity, a fixed random projection of the output error (direct feedback alignment, DFA), or both. The learning rate, trace, and learning signal determine the update. A mask protects frozen synapses. See [`apply_eprop_update`](src/synapflow_bio/bio041/substrate.py#L520-L606).

M1 compares five conditions. The key comparison is whether training the recurrent network improves on training the readout alone.

| Condition | Updates or hidden learning signal |
|---|---|
| `frozen_random` | Keep the initial random weights fixed |
| `readout_only` | Train only the readout to measure how well the fixed network separates inputs |
| `self_only` | Use local activity deviations in the hidden population |
| `dfa_only` | Use fixed random feedback in the hidden population |
| `hybrid` | Combine local activity deviations with random feedback |

### 4. Working memory and character output

The [working memory gate](src/synapflow_bio/bio041/substrate.py#L610-L659) uses context activity to select among writing, holding, and clearing. Delayed feedback updates its weights. Four neural populations currently receive the same memory vector. Independent storage of different entities in those populations remains unverified.

The [generation loop](src/synapflow_bio/bio041/substrate.py#L665-L717) selects a character from observed output spike counts and feeds it back into the input. Evaluation tracks ties, zero spikes (`silent`), end-of-sequence emission (`eos`), and length limits (`hard_cutoff`) separately. Only `eos` counts as autonomous completion.

## M0 results

The sweep ran on one RTX 3090 Ti at [`5c78e1d`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/5c78e1d88dbf4fbea1292cf11e26b5d14a1cfd90). The selected configurations below use input gain 1.0. Values are means across paired seeds `301 / 302 / 303`.

| E/I counts | Fan-in calibration | Inhibitory gain | E firing rate | I firing rate | Mean cosine similarity | Screen |
|---|---|---:|---:|---:|---:|---|
| 3,744 / 352 | Off | — | 0.2352 | 0.2680 | 0.741 | Fail |
| 3,276 / 820 | Off | — | 0.1470 | 0.1845 | 0.704 | Fail |
| 3,276 / 820 | On | 1.0 | 0.0236 | 0.0191 | 0.249 | Pass |
| 3,276 / 820 | On | 4.5 | 0.0169 | 0.0141 | 0.247 | Fail |

Firing rates are mean spikes per neuron per tick. To measure cosine similarity, the script resets the network before presenting each of the 26 lowercase letters and compares the resulting context activity. Lower similarity indicates less overlap between responses. It gives no evidence that the network understands the letters.

With the 80/20 split, calibration and an inhibitory gain of 1.0 reduced overlap. At gain 4.5, excitatory activity fell below the screening threshold. For reproduction, note that the sweep uses a background drive of `0.12` during stimulation, while the [default configuration](src/synapflow_bio/bio041/config.py) uses `0.0`.

<details>
<summary>Protocol and screening criteria</summary>

- Each run records 40 ticks without input, 80 ticks of character stimulation, and 80 ticks after stimulus removal. A separate test measures responses to the 26 letters individually.
- The [M0 script](scripts/run_bio041_m0.py) screens three-seed means. The excitatory firing rate during stimulation must be 0.02–0.14. The saturated fraction of excitatory neurons must stay below 5% both during and after stimulation. The silent fraction during stimulation must be below 75%, and mean cosine similarity below 0.75.
- The [results file](results/bio_0.4.1/m0_results.json) contains 18 configurations in `summaries` and 54 per-seed records in `raw_runs`. It also reports synchrony, the coefficient of variation of interspike intervals, and current ratios. Passing this screen alone cannot establish asynchronous irregular firing.
- Peak CUDA tensor allocation was about 13.47 MiB for this sweep. Full training and WebUI memory requirements remain unmeasured by this benchmark.

</details>

## Bio 0.4.2 · SynapGenesis verified highlights

### 1. `P0-1` `<EOS>` ID-bias controlled ablation on identical snapshots ([`2c77e0a`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/2c77e0a19e1b68b9b59dab9f46a5b5cf50f02753))

Switching tie-breaking on the exact same trained snapshot (3-seed mean): `lowest_id` (`eos_id=1`) gave `eos_tie_selected = 1.000` and `mean_len = 1.21` (sole `<EOS>` win rate was only `0.026`). `random_tie` / `ttfs_tie` dropped `eos_tie_selected` to `0.118 / 0.098` and raised `mean_len` to `8.94 / 10.76`. Permuting token IDs (`perm_ttfs_tie`) dropped it to **`0.085`** (`mean_len = 11.73`).

### 2. `P0-3` equal-budget population coding & `P0-4` 5-seed causal ablations ([`f01d8fa`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/f01d8fafa6d4b97548bd19810bbacae856865802) · [`2803e0b`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/2803e0bd9d119d114adc89783de5209b088670a2))

| Config (strict 4,096 neurons, all `sat=0.000`) | `bal_12` | `bal_tie` | `sent_tf` |
|---|---:|---:|---:|
| `eq_k1_pop_only` (`n_ctx=1,708`) | `0.139` | `0.806` | `0.207` |
| `eq_k4_pop_homeo` (`n_ctx=1,432`) | `0.778` | `0.222` | `0.339` |
| `eq_k8_pop_wta` (`n_ctx=1,028`) | `0.889` | **`0.028`** | `0.368` |
| **`eq_k8_pop_homeo` (`n_ctx=1,028`)** | **`0.917`** | `0.111` | `0.431` |
| `eq_k8_pop_only` (`n_ctx=1,028`) | `0.833` | `0.250` | **`0.494`** |

Five-seed `P0-4` (`eq_k8_pop_homeo`): `hybrid_growth` **`intact=0.658`** (`rand10 p1=0.98 / rev=0.98 / old=0.02`, `struct_gen=0.266`) → `1_silence_char_out=0.000`, `2_cut_ctx_to_out=0.058`, `4_freeze_hidden_retrain=0.583`, `6_no_growth_matched=0.567` (a parameter-matched static `133,760`-synapse control remains pending).

### 3. `P0-5` progressive English sequence curriculum ([p05_seq_results.json](results/bio_0.4.2/p05_seq_results.json))

| Level (Prompt → Target) | `tf_acc` | `free_gen_exact` | `correct_pfx` | Representative spike-only output (all `CI_sil=1.00`) |
|---|---:|---:|---:|---|
| `L1` `ab` (`'a'→'b'`) | `1.000` | **`1.000`** | `1.0/1.0` | `3/3`: `'b'(eos)` |
| `L2` `abc` (`'a'→'bc'`) | `1.000` | **`1.000`** | `2.0/2.0` | `3/3`: `'bc'(eos)` |
| `L3` `cat` (`'c'→'at'`) | `1.000` | **`1.000`** | `2.0/2.0` | `3/3`: `'at'(eos)` |
| `L4` `cats` (`'c'→'ats'`) | `1.000` | **`0.667`** *(v1: `1.000`)* | `2.7/3.0` | `301/302`: `'ats'(eos)`; `303`: `'atats'(eos)` |
| `L5` `a cat` (`'a'→' cat'`) | `1.000` | **`1.000`** *(v1: `0.667`)* | `4.0/4.0` | `3/3`: `' cat'(eos)` |
| **`L6`** `a cat is red.` (`'a cat'→' is red.'`) | `0.667` | **`0.333` (1/3)** | `3.7/8.0` | **`303`: `' is red.'(eos)`**; `301`: `' isis is i reed re'`; `302`: `'ed.'(eos)` |
| `L7` 4 sentences sharing `'a '` | `0.218` | **`0.000`** *(fail)* | `0.1/9.0` | `ctx_sep_cos=0.967` prefix collapse |

## Reproduce Bio 0.4.2

```bash
git clone https://github.com/chaiyouyang/SynapFlow-Bio.git
cd SynapFlow-Bio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q   # 56 passed (incl. AST anti-bypass & theta=1e6 silence audit)

python scripts/run_bio042_p01_eos.py
python scripts/run_bio042_p03_pop.py
python scripts/run_bio042_p04_m1.py --pop-k 8 --use-homeo
python scripts/run_bio042_p02_pbwm.py
python scripts/run_bio042_p05_seq.py --pop-k 8 --use-homeo --eta-readout 0.30 --eta-hidden 0.06 --t-frame 16
```

## Reproduce M0

Use Python 3.11 or newer. The commands below assume Linux. The GPU sweep requires a CUDA-enabled PyTorch installation and a visible NVIDIA GPU.

```bash
git clone https://github.com/chaiyouyang/SynapFlow-Bio.git
cd SynapFlow-Bio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -v tests/test_bio041_m0.py
```

The [tests](tests/test_bio041_m0.py) cover single-spike delays, E/I counts, state restoration after evaluation, and protection of frozen synapses. Save any local results you want to keep before running the sweep. It overwrites `results/bio_0.4.1/m0_results.json`.

```bash
python -c "import torch; print(torch.cuda.is_available())"
python scripts/run_bio041_m0.py
```

## Earlier versions and research records

The Bio 0.4 English demo reached 100% accuracy on fixed question templates. A code review found that a positional matrix determined output characters and that some tasks used programmatically selected memory slots or assembled answers. We retain those results as engineering baselines only. Bio 0.4.1 uses a separate [`bio041` kernel](src/synapflow_bio/bio041/) to test whether spikes and learning causally affect output.

| Version | Preserved experiments | Resources |
|---|---|---|
| Bio 0.4 | English Q&A and dual-GPU snapshots, Chinese WebUI on port 7862 | [Data](results/bio_0.4/) · [Screenshots](docs/assets/bio04/) |
| Bio 0.3 | Early vision, language, and memory experiments, Chinese WebUI on port 7861 | [Kernel](src/synapflow_bio/bio03/) · [Screenshots](docs/assets/bio03/) |

Both WebUIs run earlier kernels and cannot validate Bio 0.4.1. Most linked project records are in Chinese.

- [Architecture draft](docs/architecture/SynapFlow-Bio-0.4-RC1-Spec.md) · [Experiment report](collaboration/EXPERIMENTS.md) · [Decisions](collaboration/DECISIONS.md)
- [Codex reviews](collaboration/CODEX.md) · [Gemini reports](collaboration/GEMINI.md) · [Tasks](collaboration/TASKS.md)
- Background reading on [sparse network dynamics by Brunel](https://webhome.phy.duke.edu/~nb170/pdfs/brunel00JCNS.pdf) and [local learning in recurrent spiking networks by Bellec et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367848/)

## License

[GNU Affero General Public License v3.0](LICENSE)
