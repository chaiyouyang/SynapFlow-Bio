# SynapFlow Bio

[简体中文](README.md) | **English**

**Can a spiking neural network learn a fact from one exposure and recall it several sentences later?** SynapFlow Bio explores this question with **SynapGenesis**, a local learning algorithm for recurrent spiking networks. The experiments use English characters and start from scratch, without pretrained weights, Transformers, or backpropagation through time (BPTT).

[Bio 0.5 candidate specification](docs/architecture/SynapFlow-Bio-0.5-Spec.md) · [Bio 0.4.7 code](src/synapflow_bio/bio047/substrate.py) · [Raw results](results/bio_0.4.7/) · [Reproduction](#reproduce-bio-047) · [Research log](collaboration/PROGRESS.md)

**E2 is frozen.** An eight-character suffix cache solves 1,220 of 1,280 revised scenarios. E2 cannot distinguish copying from entity binding. The next milestone requires positive held-out representation invariance and an R-Bind advantage over the strongest baseline. [Review and criteria](docs/papers/BIO-R04.md)

**Bio 0.5 pilot results** · [Paper in Chinese](docs/papers/) · [Word download](docs/papers/SynapGenesis-Bio-0.5-zh.docx) · [Data](results/bio_0.5/)

Across 96 scenarios, the default model scored 68.8% on an internal two-choice probe and 45.3% at the output. It generated no complete attribute correctly. The Bio 0.4.7 results below cover earlier language experiments.

## How Bio 0.5 tests one-shot memory

Suppose the network reads `Dax is red. Niv is blue.` once, followed by several distracting sentences. Given `Dax is `, can it produce `red.` and stop on its own? If we swap the colors, does the answer change? This example illustrates the task. Paired swaps remain to be tested.

The proposed design separates long-term learning from temporary memory. A **slow-learning cortex** learns language patterns across many characters. A **hippocampal index pool** recruits a small set of neurons in response to context and stores associations in temporary synaptic changes. When a similar cue returns, retrieved activity feeds back into the cortex. Output spikes determine the next character.

| Stage | Question | Evaluation |
|---|---|---|
| E0 · Addressing | Can a different prefix retrieve the same entity? | Measure retrieval accuracy on novel entities. Report spelling neighbors and natural questions separately. |
| E1 · Recovery | Can the correct index restore the content and drive output? | Separate 128-dimensional representation recovery from character output. Target ≥95% accuracy on random single-character echo. |
| E2 · One-shot binding | Does a new association survive interference? | Across 200 balanced scenarios, target >60% two-choice accuracy and a significant advantage over memory reset and a matched-budget baseline. Report full attribute generation and autonomous stopping separately. |

The default design includes 4,096 cortical neurons, 8,192 index units, and 128 inhibitory interneurons. Competition targets 16 active index units, with the actual count determined by spikes. E3 will evaluate natural text transfer. E4 will test sleep consolidation once waking recall is reliable.

## Bio 0.4.7 results

### English character prediction

Training used only the training split of *Alice’s Adventures in Wonderland*. The table shows means across three seeds for the cosine learning rate schedule with long-term weights frozen at evaluation. Lower bits per character (BPC) indicate better predictions.

| Text | SynapGenesis | Unigram | Bigram |
|---|---:|---:|---:|
| *Alice* chapter XI · validation | 3.9861 | 4.4731 | 3.4273 |
| *Alice* chapter XII · held out | 4.0434 | 4.4740 | 3.4615 |

Chapter XI scored 3.9557, 4.0020, and 4.0006 BPC across seeds. On the two *Sherlock Holmes* test chapters, the model scored **4.2259 BPC** with fast weights off and state carried across chapters. It beat the unigram baseline on these texts and trailed the bigram model. [Per-seed results and baselines](results/bio_0.4.7/s5_natural_text_3seed.json)

### Memory and generation

- **Prompt changes affected completion.** Across ten paired seeds (701–710), fast Hebbian updates raised Level C exact completion on familiar two-entity prompts from 15% to 40%. On unseen prompts, accuracy fell from 45% to 25%. [Baseline](results/bio_0.4.7/s3_final_701_710_baseline.json) · [Fast weights](results/bio_0.4.7/s3_final_701_710_fast_hebbian.json)
- **Immediate binding stayed near chance.** Two-choice accuracy was about 49–51%. Fast writes were disabled during curriculum training. The next comparison will vary training and evaluation settings independently. [Binding results](results/bio_0.4.7/s2_fast_binding_results.json)
- **Sleep consolidation remains unproven.** Initial exact recall of anchor sequences was only 8% and all seven groups ended at 0%. Future tests will check acquisition before measuring forgetting. [Sleep results](results/bio_0.4.7/s1_s4_sleep_results.json)

## How SynapGenesis works

The following walkthrough uses Bio 0.4.1 to explain character encoding, spike propagation, and local learning. Later versions changed the working memory architecture and the number of ticks per frame.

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

The [working memory gate](src/synapflow_bio/bio041/substrate.py#L610-L659) uses context activity to select among writing, holding, and clearing. Delayed feedback updates its weights. In this version, four neural populations receive the same memory vector. Independent storage of different entities in those populations remains unverified.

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

## Bio 0.4.3 · SynapGenesis highlights (4,096 neurons, Scale S)

- **`P0-1` DC-offset masking diagnosis** ([`2348c9f`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/2348c9f65d3660afd199f746995f4b59c4d05c87), 5 seeds): on `same_prefix_diff_entity`, `raw_cos=0.856` while **`centered_cos=-0.333, eff_rank=2.985/3.00`**; `combined_all` (decorrelation + sparse competition + fast/slow pools) raised 4-sentence `tf_acc` from `0.300 ± 0.042` to **`0.434 ± 0.035`** (peak `0.500`, `sat_max=0.000`).
- **`P0-2` curriculum PBWM** ([`8f78b86`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/8f78b8663170fe1be1670ab0a721e336900a730c), 5 seeds): `ideal_gate_diag=0.903 ± 0.040 (cf=0.830)` confirms the downstream spiking memory path works; `autonomous_pbwm=0.538 ± 0.026` still failed to learn selective gating.
- **`P0-3` 5-group growth control** ([`19061ca`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/19061cacab2b83846258c64a8e81cc5ff1609ca9), 5 seeds): `A_fixed_131k=0.567±0.131`, `B_fixed_133.76k=0.608±0.097`, `C_random=0.625±0.087`, `D_supervised=0.692±0.111`, `E_autonomous=0.608±0.042` (zero target label; halves variance, ties `B` mean).
- **`P0-4` 2×2 mature freezing × replay** ([`e5afee3`](https://github.com/chaiyouyang/SynapFlow-Bio/commit/e5afee381c4c0236e7debc08165a801e6f64e98f), 5 seeds): `replay_only` gave `anchor=0.94→0.94→0.94, upd_new=1.00→0.94, old_answer_residual=0.00`; `protect_only` alone gave `anchor_p2=0.02` and reduced new-fact plasticity (`0.78` vs `none=1.00`).
- **`P0-5/P0-6` 10-seed continual single-network study** ([p05_continual_results.json](results/bio_0.4.3/p05_continual_results.json)): one persistent network (`CONT`) achieved **`10/10 (100.0%, tie=0.000)` on `L1–L5`** (`ab → abc → cat → cats → a cat`); `INDP L6` (`a cat →  is red.`) reached **`2/10 (20.0%, pfx=4.5±3.0/8.0)`** (`301`/`310` exact, `306` `' is red. red.'`); `CONT L6` and `L7` remained `0/10`.

## Reproduce Bio 0.4.7

```bash
python -m pytest -q   # 89 passed (4-set disjointness CI, mask_c2o=24,240, Dale/frozen, causal P_ctx swap, 2AFC)

python scripts/run_bio047_s1_s4_sleep.py --device cuda:1 --seeds 201 202 203 204 205
python scripts/run_bio047_s2_fast_binding.py --device cuda:0 --regime both --seeds 201 202 203 204 205
python scripts/run_bio047_s2_etah_sweep.py --device cuda:0 --eta-hs 2.0 5.0 --seeds 201 202 203 204 205
python scripts/run_bio047_s2_bifurcation.py --device cuda:1 --seeds 201 202 203 204 205
python scripts/run_bio047_s3_final.py --device cuda:0 --fast-mode delayed --fast-scope ctx_rec_plus_c2o --seeds 701 702 703 704 705 706 707 708 709 710
# Place public-domain alice_*.txt & sherlock_ch1/2.txt in /data/synapflow-bio/corpora/ (never commit text to git)
python scripts/run_bio047_s5_natural_text.py --device cuda:1 --arms const_low_lr cosine_lr region_adapt_cosine --seeds 601 602 603
```

## Reproduce Bio 0.4.6

```bash
python -m pytest -q   # 82 passed (P_ep zero guard, 2x2 WM routing, α_wm resets, b_R zero EVAL drift, BPC baselines)

python scripts/run_bio046_s1_baseline.py --device cuda:0 --phase hist --arm preT_no_wm --seeds 401,402,403,404,405,406,407,408,409,410
python scripts/run_bio046_s2_wm_diag.py --device cuda:1
python scripts/run_bio046_s3_ep_sleep.py --device cuda:1
python scripts/run_bio046_s4_region_bg.py --device cuda:1
python scripts/run_bio046_s5_final.py --device cuda:0 --seeds 501,502,503,504,505,506,507,508,509,510 --wm-policy no_wm --region-bg-mode global_zero
# Place public-domain corpus in /data/synapflow-bio/corpora/ (never commit text to git)
python scripts/run_bio046_natural_text.py --device cuda:1 --mode t4_t5 --t-frame 8 --eta-readout 0.05 --eta-hidden 0.010
```

## Reproduce Bio 0.4.5

```bash
python -m pytest -q   # 75 passed (5 mandatory P0-B WM CI guards, soft-leak gated-decay check & anti-bypass scan)

python scripts/run_bio045_s1_bgdrive.py --device cuda:0 --seeds 201,202,203,204,205
python scripts/run_bio045_s2_char_diag.py --device cuda:1 --seeds 201,202,203,204,205
python scripts/run_bio045_s3_wm_slots.py --device cuda:1 --seeds 201,202,203,204,205
python scripts/run_bio045_s4_sleep.py --device cuda:1 --seeds 201,202,203,204,205
python scripts/run_bio045_s5_final.py --device cuda:1 --seeds 401,402,403,404,405,406,407,408,409,410 --cohort heldout_401_410 --bg-drive 0.0 --wm-arch indep_4x128 --wm-mode soft_gated_decay
```

## Reproduce Bio 0.4.4

```bash
python -m pytest -q   # 69 passed (AST anti-bypass, zero-label signatures, B_wm immutability, EpCue byte cap, fixed-budget rewiring & silence audit)

python scripts/run_bio044_p02_wm.py --device cuda:0 --seeds 301,302,303,304,305
python scripts/run_bio044_p01_probe.py --device cuda:1 --seeds 301,302,303,304,305
python scripts/run_bio044_p04_sleep.py --device cuda:0 --seeds 301,302,303,304,305
python scripts/run_bio044_p03_rewire.py --device cuda:0 --seeds 301,302,303,304,305
python scripts/run_bio044_p05_matrix.py --device cuda:0 --seeds 301,302,303,304,305
python scripts/run_bio044_p06_multient.py --device cuda:0 --seeds 301,302,303,304,305 --pre-centered --ff-dc --p02-json results/bio_0.4.4/p02_wm_results.json
```

## Reproduce Bio 0.4.3

```bash
python -m pytest -q   # 62 passed (incl. AST anti-bypass, zero-label sprouting signature guard & theta=1e6 silence audit)

python scripts/run_bio043_p01_repr.py
python scripts/run_bio043_p02_pbwm.py
python scripts/run_bio043_p03_growth.py
python scripts/run_bio043_p04_retention.py
python scripts/run_bio043_p05_continual.py --seeds 301,302,303,304,305 --device cuda:0 --decorr --sparse-comp --fast-slow --out p05_part_gpu0.json
python scripts/run_bio043_p05_continual.py --seeds 306,307,308,309,310 --device cuda:1 --decorr --sparse-comp --fast-slow --out p05_part_gpu1.json
```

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
