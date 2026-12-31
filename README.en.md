# SynapFlow Bio

[简体中文](README.md) | **English**

SynapFlow Bio is a recurrent spiking neural network trained from scratch. We call its learning algorithm **SynapGenesis**. Our research asks whether local synaptic updates can teach the network to predict English characters, retain information through distractions, and generate new sequences from its own spikes.

**Bio 0.4.7 · SynapGenesis · Scale S** · [Bio 0.4.7 Data](results/bio_0.4.7/) · [Implementation](src/synapflow_bio/bio047/substrate.py) · [Reproduce Bio 0.4.7](#reproduce-bio-047) · [Development log](collaboration/PROGRESS.md)

> **Bio 0.4.7 highlights (`pytest 89/89 passed`, base `4,096 / 131,072`, separate fast-weight ledger `24,240`/`42,472`, zero pretrained / Transformer / BPTT / corpus in git)**:
> - **Full unseen novel chapter 3-seed mean drops below `4.0 BPC` + cross-book *Sherlock Holmes* transfer (3 seeds `601–603`)**: Pure `cosine_lr` decay lowered the 3-seed mean on **full unseen *Alice* Ch. XI (`10,317` chars)** to **`3.9861 BPC`** (per seed `3.9557 / 4.0020 / 4.0006`, `-0.487` vs `unigram 4.4731`) and Ch. XII (`11,559` chars) to **`4.0434 BPC`**. Under frozen `W_long` (`drift=0.0`), zero-shot transfer to **full *Sherlock Holmes* (`#1661` Ch. 1+2, `95,177` chars)** reached **`4.2259 BPC` (`-0.220` vs *Alice*-train `unigram`, still behind `bigram 3.600`)**.
> - **Brand-new `[701..710]` paired & historical `[501..510]` verification**: `fast_hebbian_only` lifted `[701..710]` `Level_C` from `0.150 (0/10) → 0.400 (3/10)` and `Level_D_bal` from `0.100 → 0.250`, but `Level_C unseen_ctx` dropped **`0.450 → 0.250`** (prompt-overfitting risk); historical `[501..510]` `Level_C` reached **`0.650 (4/10, s=506 unseen=1.00)`**. Causal ablation (`disable_fast_exact`) honestly attributes these gains to **training-time `W_long` scaffolding**, not test-time fast recall.
> - **Honest unsolved items & current status**: Following Codex `BIO-0049` (`6/10`), development is **paused under `BIO-D27`** pending review of `BIO-0050` (`Bio 0.4.8` design). 200-scenario fast binding (with `allow_fast_write=False` during curriculum) stayed flat at `2AFC=0.491–0.511` across `eta_h ∈ {0.45, 2.0, 5.0}`; strict 4-set disjoint `k=1/3/6` attractor-chain sleep stayed at `p3=0.00` (`init_anchor_seq=0.08`, out-of-alphabet/silent rate rose to `0.660`); `Scheduled Local Rollout` regressed; `AND held=0.000`.

## Research progress

| Stage | Research question | Current evidence |
|---|---|---|
| **Bio 0.4.7 Natural Text** | Can a full unseen chapter break `4.0`? Does it transfer to *Sherlock*? | ✅ **Breakthrough** (`Ch.XI` mean `3.9861` [seeds `3.9557/4.0020/4.0006`], `Ch.XII=4.0434`, *Sherlock* `4.2259`) |
| **Bio 0.4.7 `S2B/S3`** | Do Fast Hebbian & Rollout improve `Level C/D`? | 🟡 **Partial** (`[701..710] C 15%→40%`, `[501..510] C=65%`, train scaffolding) |
| **Bio 0.4.7 `S2A`** | Can zero-target Hebbian solve 2AFC fast binding? | 🔴 **Failed** (`eta_h=0.45/2/5` all `2AFC=0.49–0.51`) |
| **Bio 0.4.7 `S1/S4`** | Does `k=1/3/6` sleep retain disjoint anchors? | 🔴 **Failed** (`p3=0.00`, `k=6 ft=0.660`) |
| **Bio 0.4.6 `S1/S5`** | Can `pre_centered_elig` unlock 4-entity & `"and"` generation? | ✅ Archived (`[501..510] A=95%, C=55%, D=30%`, `BIO-0045` `88/100`) |
| **Bio 0.4.1–0.4.5** | Single-path delay, E/I balance, `<EOS>`, `k=8`, `bg=0.0`, `seed=407` | ✅ Archived |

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
