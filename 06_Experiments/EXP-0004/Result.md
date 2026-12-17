---
schema_version: "1.0"
id: EXP-0004-RESULT
type: experiment-result
title: "EXP-0004 Result: METHOD-0003 FD-GNN Gate 0, Gate 1 (litho), and Gate 2 (resist W5 Probe) on DATA-0001"
lifecycle_status: active
authority_class: working
authority_scope: bounded-experiment-result
created_by: ai
content_origin: experiment
created_at: 2026-12-17
updated_at: 2026-12-17
owner: project-lead
review_status: unreviewed
reviewed_by:
approved_by:
approval_ref: "Executed under project-lead approved and frozen EXP-0004/Plan.md (2026-12-16)"
core_alignment: pass
experiment_id: EXP-0004
experiment_state: completed
run_ids: [RUN-EXP-0004-000, RUN-EXP-0004-001, RUN-EXP-0004-002, RUN-EXP-0004-003, RUN-EXP-0004-004, RUN-EXP-0004-005, RUN-EXP-0004-006, RUN-EXP-0004-007, RUN-EXP-0004-008, RUN-EXP-0004-009, RUN-EXP-0004-010]
evidence_ids: [EV-0007]
decision_ids: []
exclude_from_synthesis: false
---

# `EXP-0004` (`METHOD-0003` FD-GNN on `DATA-0001`) — Result

> **Boundary Notice:** Observations in Section 3 are separated strictly from post-hoc diagnostics (Section 4) and interpretation (Section 5). Per `ADR-0003` and `AGENTS.md` §10/§11, these single-seed (`seed=42`) pilot results advance candidate `METHOD-0003` from `specified` to `tested` (`lifecycle_status: draft`, `candidate-method-only`) without promoting it to `selected`, creating an ADR, verifying `EV-0007`, or modifying `00_Project_Core/`.

## 1. Result boundary

- **Frozen Plan path/hash:** `06_Experiments/EXP-0004/Plan.md` (`plan_frozen_at: 2026-12-16`, `sha256: aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- **Included `RUN-ID`s:**
  - Gate 0 pre-freeze verification: `RUN-EXP-0004-000` ($13/13$ physics/symmetry/plumbing tests PASS + real `MetalSet` smoke + `pack_metalset_pilot.py --dry-run`)
  - Gate 1 (`128x128` `litho`): `RUN-EXP-0004-001` (`b0`), `RUN-EXP-0004-002` (`b2`), `RUN-EXP-0004-003` (`c2_l0`), `RUN-EXP-0004-004` (`c2_g2`), `RUN-EXP-0004-005` (`direct_cnn`)
  - Gate 2 (`128x128` `resist` `W5` probe): `RUN-EXP-0004-006` (`w5_resist_pure/b0`), `RUN-EXP-0004-007` (`w5_resist_sigmoid/b0`), `RUN-EXP-0004-008` (`w5_resist_pure/c2_g2`), `RUN-EXP-0004-009` (`w5_resist_sigmoid/c2_g2`), `RUN-EXP-0004-010` (`w5_resist_direct/direct_cnn`)
- **Excluded `RUN-ID`s and preregistered reason:** None (zero failed, invalidated, or omitted runs; optional `c2_g1` comparator was left `INCLUDE_C2_G1 = False` per Plan §2).
- **Data/config/code versions:**
  - `DATA-0001` (`MetalSet` pilot tar `payload_sha256: ef18dc21a54f17583ddfc6072fd5fabd3a15f27653719fc8aa1d4567ccf9110f`, `cross_split_family_overlap == 0`, $1{,}000 / 200 / 200$ unique $D_4$+translation canonical families): `pilot_train.csv` (`bcb60efc...`), `pilot_val.csv` (`21794480...`), `pilot_test.csv` (`c848820d...`)
  - Configs: `configs/exp0004_pilot_128.yaml` (`69428b8e...`), `configs/exp0004_w5_resist_probe.yaml` (`aae556f2...`)
  - Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` on branch `feat/fd-gnn-alt1-alt4-g2-exp0004`
  - Compute environment: Tier 2 Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM), `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`, `seed=42`
- **Analysis timestamp:** `2026-12-17`
- **Reproducibility status:** Complete single-seed (`seed=42`) reproducible artifacts (`*_best.pt`, `*_train_metrics.json`, `*_test_eval.json`, `exp0004_colab_summary.json`) archived on Google Drive with SHA-256 hashes recorded in `Run_Log.md`; independent 3-seed replication (`42`, `123`, `456`) and $256 \times 256$ / full-split runs have not yet been executed, so `experiment_state` remains `completed` (not yet `verified`).

## 2. Deviations and validity

| Deviation | Run | Reason | Impact assessment | Preregistered result still valid? |
|---|---|---|---|---|
| `git_dirty: true` reported by `run_metadata.py` in Colab | `RUN-EXP-0004-001`–`010` | `pip install -q -e .` created untracked `src/fd_gnn.egg-info/` inside the cloned checkout of `ec8cbab` | Zero source-code changes; `git rev-parse HEAD` remained `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` across all $10$ runs | Yes |
| Wall-clock time $\approx 48\text{–}49\,\mathrm{min}$ per 50-epoch run on Tier 2 Colab L4 | `RUN-EXP-0004-001`–`010` | On-the-fly CPU decoding/resizing of $2048 \times 2048$ PNGs in `DataLoader(num_workers=2)` dominated epoch wall time (~$58\,\mathrm{s/epoch}$ vs. $< 4\,\mathrm{ms/img}$ GPU eval); Plan §6.1 $45\,\mathrm{min}$ cap applies to Tier 1 local RTX 4060 | None on model quality; all runs completed preregistered $50$ epochs (or preregistered early-stop at epoch $38$ for `RUN-EXP-0004-006`) with identical data pipeline | Yes |
| `DirectCNN` evaluated once (`w5_resist_direct`) in Gate 2 rather than duplicated under `--no-resist-sigmoid-head` and `--resist-sigmoid-head` | `RUN-EXP-0004-010` | `DirectCNN` does not use a `SOCS-FFT` renderer and uses its native output activation | Prevents redundant compute while preserving fair baseline comparison | Yes |

- **Invalid runs:** None ($0/11$).
- **Missing artifacts:** None. All $10$ test evaluation JSONs, $10$ training metric JSONs, `colab_env_meta.json`, and `exp0004_colab_summary.json` were retrieved and hash-verified.
- **Known confounders realized:**
  1. Thin-mask `litho` near-saturation (`W5`): `b0` already reached $0.0154\%$ `NMSE` ($99.75\%$ `SSIM`) on `litho`, confirming single-condition thin-mask near-linearity as anticipated in Plan §7.
  2. Scalar-sigmoid background bias floor in `RUN-EXP-0004-007` and `RUN-EXP-0004-009`: both sigmoid-calibrated runs retained `min_intensity` $\approx 0.0545\text{–}0.0547$ after $50$ epochs under `AdamW(lr=1e-3)` (compared to `resist` mean intensity $0.0241$), dominating global `MSE`/`NMSE`/`SSIM` despite substantially sharper contours (`contour_iou = 0.9059` for `c2_g2`).
  3. Resolution downsampling ($2048 \times 2048 \to 128 \times 128$) and `uint8` quantization of `DATA-0001` PNGs.
- **Validity limitations:** Single implicit fixed optical condition (no $\alpha$ in `DATA-0001`); unverified local PNG physical units and simulator provenance (`EV-0007` remains `unverified`); single seed (`seed=42`); $128 \times 128$ pilot resolution ($K_{\mathrm{cut}} = 16$, $R = 12$).

## 3. Preregistered observations

### 3.1 Gate 0 — Physics, Symmetry, Anti-Holonomy, and Plumbing (`RUN-EXP-0004-000` & Colab Cell 4)

- Local CPU (`Python 3.8.20`, `torch 2.4.1+cpu`): $13/13$ tests PASS, $0$ failed, $0$ skipped; $2$-sample real `MetalSet` smoke train/eval PASS (`max_spatial_rel_l2 = 1.37e-7`, `max_phase_rel_l2 = 9.80e-8`, `socs_neg_fraction = 0.0` vs. `sparse_neg_fraction = 30.24%`); `scripts/pack_metalset_pilot.py --dry-run` PASS ($1{,}400$ families, $5{,}600$ PNGs, `cross_split_family_overlap == 0`).
- Colab Pro `NVIDIA L4` (`Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`): Gate 0 Cell 4 exited with code `0` (`21 s`, `GATE0_PASSED = True`).

### 3.2 Gate 1 — Primary `litho` Aerial Validation ($128 \times 128$, $200$ Unseen Families, `RUN-EXP-0004-001`–`005`)

| Model | Params | Test `MSE` | Test `NMSE` (mean $\pm$ std / median) | Shifted `(5,-7)` `NMSE` | `SSIM` | Contour IoU | Spectral Rel-$L_2$ | `ShiftErr` (max rel-$L_2$) | `PhaseErr` (max rel-$L_2$) | `W3` Sparse Neg% (vs. `SOCS` $0\%$) | Eval Latency / Train Peak VRAM | Run ID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `b0` | $19{,}128$ | $6.850 \times 10^{-7}$ | $0.0154\% \pm 0.0039\%$ / $0.0144\%$ | $0.0154\%$ ($0.0\%$) | $0.99747$ | $99.30\%$ | $0.01232$ | $1.14 \times 10^{-7}$ | $8.34 \times 10^{-8}$ | $30.57\%$ | $0.50\,\mathrm{ms}$ / $225.1\,\mathrm{MiB}$ | `RUN-EXP-0004-001` |
| `b2` | $232{,}424$ | $4.616 \times 10^{-7}$ | $0.0103\% \pm 0.0026\%$ / $0.0098\%$ | $0.0119\%$ ($+15.6\%$) | $0.99897$ | $99.33\%$ | $0.01009$ | $5.99 \times 10^{-3}$ | $1.02 \times 10^{-1}$ | $31.12\%$ | $2.37\,\mathrm{ms}$ / $1{,}292.8\,\mathrm{MiB}$ | `RUN-EXP-0004-002` |
| `c2_l0` | $273{,}432$ | $7.421 \times 10^{-7}$ | $0.0168\% \pm 0.0057\%$ / $0.0154\%$ | $0.0168\%$ ($0.0\%$) | $0.99879$ | $98.93\%$ | $0.01280$ | $1.31 \times 10^{-7}$ | $1.16 \times 10^{-7}$ | $31.14\%$ | $3.74\,\mathrm{ms}$ / $2{,}068.0\,\mathrm{MiB}$ | `RUN-EXP-0004-003` |
| `c2_g2` | $347{,}544$ | $5.754 \times 10^{-7}$ | $0.0129\% \pm 0.0034\%$ / $0.0120\%$ | $0.0129\%$ ($0.0\%$) | $0.99890$ | $99.17\%$ | $0.01128$ | $1.41 \times 10^{-7}$ | $1.22 \times 10^{-7}$ | $31.12\%$ | $3.77\,\mathrm{ms}$ / $2{,}083.0\,\mathrm{MiB}$ | `RUN-EXP-0004-004` |
| `direct_cnn` | $362{,}321$ | $1.091 \times 10^{-5}$ | $0.2321\% \pm 0.0384\%$ / $0.2285\%$ | $0.2352\%$ ($+1.3\%$) | $0.99334$ | $94.88\%$ | $0.04803$ | $1.38 \times 10^{-2}$ | $1.26 \times 10^{0}$ | n/a | $1.07\,\mathrm{ms}$ / $557.1\,\mathrm{MiB}$ | `RUN-EXP-0004-005` |

### 3.3 Gate 2 — Conditional `W5` `resist` Nonlinearity Probe ($128 \times 128$, $200$ Unseen Families, `RUN-EXP-0004-006`–`010`)

| Variant / Model | Sigmoid Head | Params | Test `MSE` | Test `NMSE` (mean $\pm$ std / median) | Shifted `(5,-7)` `NMSE` | `SSIM` | Contour IoU | Sobel $L_1$ | Spectral Rel-$L_2$ | `ShiftErr` | `PhaseErr` | `W3` Sparse Neg% | Run ID |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `w5_resist_pure / b0` | `False` | $19{,}128$ | $4.421 \times 10^{-3}$ | $25.2237\% \pm 8.8552\%$ / $23.3372\%$ | $25.2237\%$ ($0.0\%$) | $0.42793$ | $72.80\%$ | $0.11282$ | $0.49652$ | $1.33 \times 10^{-7}$ | $7.65 \times 10^{-8}$ | $22.61\%$ | `RUN-EXP-0004-006` |
| `w5_resist_sigmoid / b0` | `True` | $19{,}130$ | $6.127 \times 10^{-3}$ | $38.5758\% \pm 20.8563\%$ / $32.4848\%$ | $38.5758\%$ ($0.0\%$) | $0.09269$ | $79.85\%$ | $0.07582$ | $0.60531$ | $1.19 \times 10^{-7}$ | $7.59 \times 10^{-8}$ | $25.54\%$ | `RUN-EXP-0004-007` |
| `w5_resist_pure / c2_g2` | `False` | $347{,}544$ | $1.227 \times 10^{-3}$ | $6.5560\% \pm 1.3634\%$ / $6.5242\%$ | $6.5560\%$ ($0.0\%$) | $0.79916$ | $86.32\%$ | $0.06081$ | $0.25469$ | $2.26 \times 10^{-7}$ | $1.58 \times 10^{-7}$ | $36.98\%$ | `RUN-EXP-0004-008` |
| `w5_resist_sigmoid / c2_g2` | `True` | $347{,}546$ | $3.355 \times 10^{-3}$ | $22.1315\% \pm 13.8130\%$ / $18.5309\%$ | $22.1315\%$ ($0.0\%$) | $0.11572$ | $90.59\%$ | $0.03027$ | $0.45430$ | $6.58 \times 10^{-7}$ | $1.73 \times 10^{-7}$ | $39.11\%$ | `RUN-EXP-0004-009` |
| `w5_resist_direct / direct_cnn` | native | $362{,}321$ | $9.832 \times 10^{-5}$ | $0.4636\% \pm 0.1883\%$ / $0.4343\%$ | $0.5058\%$ ($+9.1\%$) | $0.99145$ | $94.88\%$ | $0.01014$ | $0.06672$ | $3.95 \times 10^{-2}$ | $1.00 \times 10^{0}$ | n/a | `RUN-EXP-0004-010` |

### 3.4 Preregistered Threshold Scorecard

| Preregistered Check (`Plan.md` §4) | Baseline | Candidate (`c2_g2`) | Observed Difference | Preregistered Threshold | Outcome | Artifact |
|---|---:|---:|---:|---|---|---|
| Gate 0 physics/symmetry/dry-run suite | — | $13/13$ PASS | $0$ failures | $100\%$ PASS | **Pass** | `RUN-EXP-0004-000`, Colab Cell 4 |
| Gate 1 `c2_g2` shift-equivariance error | `b2`: $5.99 \times 10^{-3}$ | $1.41 \times 10^{-7}$ | $42{,}400\times$ smaller | $< 10^{-5}$ (`b2` $> 10^{-2}$ in Gate 0) | **Pass** (`b2` trained violation $5.99 \times 10^{-3}$ / $+15.6\%$ shifted `NMSE`) | `pilot_128/c2_g2_test_eval.json` |
| Gate 1 `c2_g2` vs. `b0` `litho` test `NMSE` | $0.0154\%$ | $0.0129\%$ | **$-16.17\%$** relative | $\ge 10\%$ reduction vs. `b0` | **Pass** | `pilot_128/{b0,c2_g2}_test_eval.json` |
| Gate 1 `c2_g2` vs. `c2_l0` (`G2` vs. `L0`) `litho` `NMSE` | $0.0168\%$ | $0.0129\%$ | **$-23.03\%$** relative ($-40.0\%$ std) | Improvement under matched splits/$R$/$T$ | **Pass** | `pilot_128/{c2_l0,c2_g2}_test_eval.json` |
| Gate 1 `c2_g2` vs. `direct_cnn` `litho` `NMSE` | $0.2321\%$ | $0.0129\%$ | **$-94.44\%$** ($18.0\times$ lower) | Competitive at matched params | **Pass (strong)** | `pilot_128/{direct_cnn,c2_g2}_test_eval.json` |
| Gate 1 `c2_g2` vs. `b2` `litho` test `NMSE` (unshifted / shifted) | $0.0103\%$ / $0.0119\%$ | $0.0129\%$ / $0.0129\%$ | $+25.2\%$ / $+8.3\%$ higher `NMSE` | Lower test `NMSE` than `b2` | **Not met on single-seed `litho` `NMSE`** (`c2_g2` strictly wins symmetry & shift stability) | `pilot_128/{b2,c2_g2}_test_eval.json` |
| Gate 1/2 `Alt 4` `SOCS-FFT` nonnegativity & Hermitian validity | `SparsePairRenderer` $22.6\%\text{–}39.1\%$ neg | $0.00\%$ neg, Herm $< 10^{-8}$ | Exact nonnegativity | Residual $< 10^{-6}$, $\mathbb{P}(I<0)=0$ | **Pass** | All `*_test_eval.json` |
| Gate 2 `c2_g2` vs. `b0` `resist` `NMSE` (pure `SOCS-FFT`) | $25.2237\%$ | $6.5560\%$ | **$-74.01\%$** relative ($+13.52\,\mathrm{pp}$ IoU) | $\ge 10\%$ reduction + improved contour | **Pass (strong)** | `w5_resist_pure/{b0,c2_g2}_test_eval.json` |
| Gate 2 `c2_g2` vs. `b0` `resist` `NMSE` (`sigmoid` head) | $38.5758\%$ | $22.1315\%$ | **$-42.63\%$** relative ($+10.74\,\mathrm{pp}$ IoU) | $\ge 10\%$ reduction + improved contour | **Pass (with sigmoid bias caveat)** | `w5_resist_sigmoid/{b0,c2_g2}_test_eval.json` |
| Gate 2 `c2_g2` vs. `direct_cnn` `resist` `NMSE` | $0.4636\%$ | $6.5560\%$ (pure) / $22.1315\%$ (sig) | `direct_cnn` $14.1\times$ lower `NMSE` | Diagnostic comparator | **`direct_cnn` clearly leads pixel accuracy on `resist`** (at cost of $3.95\%$ `ShiftErr` & $+9.1\%$ shifted `NMSE`) | `w5_resist_direct/direct_cnn_test_eval.json` |

- **Primary decision-rule outcome:** **Mixed / stage-differentiated positive feasibility.**
  - **Passed:** Gate 0 ($100\%$), `W3`/`W6` `Alt 4` `SOCS-FFT` validity, `W1` exact symmetry ($< 10^{-6}$) on real trained weights, `G2` over `L0` ($-23.0\%$), mask-conditioned `c2_g2` over static `b0` on **both** `litho` ($-16.2\%$) and `resist` ($-74.0\%$ pure / $-42.6\%$ sigmoid), and massive $18.0\times$ `NMSE` superiority of `c2_g2` over parameter-matched `DirectCNN` on aerial `litho`.
  - **Not met / open gaps:** (1) On `litho`, symmetry-breaking `b2` achieved lower 50-epoch `NMSE` than `c2_g2` ($0.0103\%$ vs. $0.0129\%$, narrowing to $0.0119\%$ vs. $0.0129\%$ under `(5,-7)` shift); (2) on nonlinear `resist`, pure quadratic `SOCS-FFT` (`c2_g2`, $6.56\%$ `NMSE`) and the slowly converging 2-scalar sigmoid head ($22.13\%$ `NMSE`, $90.59\%$ IoU) trailed `DirectCNN` ($0.46\%$ `NMSE`, $94.88\%$ IoU).
- **Hypothesis outcome:** `not applicable` (`hypothesis_ids: []`, method-local evaluation of `METHOD-0003`).
- **Physical Constraint outcome:** `not tested` (`physics_constraint_ids: []`).

## 4. Post-hoc diagnostics

Every item below is explicitly labeled **post-hoc** and does not alter the preregistered outcomes above.

| Diagnostic (Post-hoc) | Reason added | Observation | Follow-up needed |
|---|---|---|---|
| Sigmoid background floor inspection (`min_intensity` & `radial_eq[0]`) | Explain why `w5_resist_sigmoid` improved `contour_iou` ($72.8\% \to 79.9\%$ for `b0`; $86.3\% \to 90.6\%$ for `c2_g2`) and halved `sobel_grad_l1` ($0.0608 \to 0.0303$) yet worsened `NMSE` and `SSIM` | Both `b0` and `c2_g2` with `ResistSigmoidHead` remained stuck at `min_intensity` $= 0.0545\text{–}0.0547$ (`radial_eq[0] = 0.0538–0.0599`) across the ~$97\%$ dark background (`resist` mean $= 0.0241$), accounting for ~$86\%$ of `c2_g2_sigmoid`'s total `MSE` ($0.0538^2 \approx 2.89 \times 10^{-3}$ out of $3.36 \times 10^{-3}$). Under `lr=1e-3` over $50$ epochs, the 2-scalar `bias` parameter moved too slowly to suppress $\sigma(c) \to 0$. | Test steeper/better-initialized shift-equivariant resist readout (e.g., $\sigma(a\,I + c) - \sigma(c)$ clamped or higher LR/initial negative bias for scalar head, or circular-padded spatial resist stage after `SOCS-FFT`) in a separate follow-on plan. |
| Cross-mask $g_M$ shuffle sensitivity (`cross_mask_gm_shuffle_diag`) | Verify `G2` side-channel contributes non-trivially after training | `c2_g2` showed nonzero shift under cross-mask $g_M$ permutation across all three runs: `litho` (`mean_abs_diff = 7.32e-6`, `max = 4.25e-4`), `resist_pure` (`mean = 4.97e-6`, `max = 7.65e-4`), and `resist_sigmoid` (`mean = 6.11e-4`, `max = 0.1203`, `mean_rel_l2 = 2.14%`). | Confirms `G2` carries active mask-conditioned information, strongest on nonlinear resist transitions. |
| CPU PNG-resize I/O bottleneck timing | Explain ~$48.8\,\mathrm{min}$ training wall time despite $0.5\text{–}3.8\,\mathrm{ms/img}$ GPU eval | `b0` ($19\mathrm{K}$ params) and `c2_g2` ($348\mathrm{K}$ params) both averaged ~$58.4\,\mathrm{s/epoch}$ on L4 because `MetalSetDataset` decoded and resized $2048 \times 2048$ PNGs on CPU each epoch. | Add optional pre-resized tensor caching (`--cache-in-ram` / SSD `.pt`) before any multi-seed or $256 \times 256$ follow-on experiment. |

## 5. Interpretation

- **Interpretation supported by observations:**
  1. **Optical aerial imaging (`litho`) strongly favors physics-structured `SOCS-FFT` + `FD-GNN`:** Embedding Hopkins-like bilinear partial coherence via `Alt 4` `SOCS-FFT` gave an $18.0\times$ `NMSE` reduction over a parameter-matched `DirectCNN` (`c2_g2` $0.0129\%$ vs. `direct_cnn` $0.2321\%$) while guaranteeing exact $1\Delta$ shift equivariance ($1.41 \times 10^{-7}$), global-phase/polarity invariance ($1.22 \times 10^{-7}$), and $0.00\%$ negative intensity.
  2. **All structural `W1`–`W4`/`W6` engineering fixes worked as designed on real data:** `SparsePairRenderer` failed catastrophically on real learned modes ($22.6\%\text{–}39.1\%$ negative intensity; $27.7\%\text{–}77.2\%$ `NMSE` distortion), empirically validating `Alt 4` `SOCS-FFT`; `b2` suffered $+15.6\%$ shifted `NMSE` degradation and $10.2\%$ phase error while `c2_l0`/`c2_g2` kept $0.000\%$ shift loss; and Shift-Invariant `G2` cut `c2_l0`'s `NMSE` by $-23.0\%$ and variance by $-40.0\%$ at $+0.03\,\mathrm{ms/img}$ cost.
  3. **Nonlinear `resist` exposes both the strength of mask conditioning and the bandlimit/readout boundary of pure quadratic `SOCS-FFT`:** Mask-conditioned `c2_g2` slashed static `b0`'s `resist` `NMSE` by $-74.0\%$ ($25.22\% \to 6.56\%$) and lifted `contour_iou` from $72.8\% \to 86.3\%$ (and to $90.6\%$ with scalar sigmoid). However, because a bandlimited ($2 K_{\mathrm{cut}} = 32$) quadratic optical intensity alone cannot synthesize sharp non-bandlimited step edges of a nonlinear resist threshold—and the 2-scalar sigmoid head suffered slow bias convergence—a purely spatial `DirectCNN` achieved far lower `resist` pixel `NMSE` ($0.46\%$), albeit at $3.95\%$ shift error and $+9.1\%$ shifted degradation.
- **Alternative explanations:**
  - `b2`'s slight `NMSE` edge over `c2_g2` on unshifted `litho` ($0.0103\%$ vs. $0.0129\%$) may reflect faster 50-epoch optimization of unconstrained real/imag layers (both `c2_l0` and `c2_g2` were still improving at epoch $50$, `best_epoch = 50`) or exploitation of dataset-fixed alignment priors that break under shift (`+15.6%` shifted degradation).
  - Part of `c2_g2`'s $-16.2\%$ gain over `b0` on `litho` could reflect approximating higher-rank ($> R = 12$) optical modes or `uint8`/downsampling nonlinearities rather than genuine thick-mask physics, since `DATA-0001` optical provenance is unverified (`EV-0007`).
- **Generalization boundary:** Strictly bounded to $128 \times 128$ downsampled `DATA-0001` (`MetalSet`) under one implicit fixed optical condition, single seed (`42`), and $1{,}000 / 200 / 200$ unique canonical families.
- **What cannot be concluded:** Cannot claim physical $2\text{–}3\,\mathrm{nm}$ calibration, multi-$\alpha$ optical generalization, superiority of `c2_g2` over `DirectCNN` on nonlinear `resist` without a proper resist readout stage, multi-seed statistical significance, or strategic Method selection (`METHOD-0003` remains unselected).
- **Conflicting Evidence/results:** Within `EXP-0004`, `c2_g2` decisively outperformed `DirectCNN` on aerial `litho` ($18.0\times$ lower `NMSE`), whereas `DirectCNN` decisively outperformed both `c2_g2` variants on nonlinear `resist` ($14.1\times$ lower `NMSE` vs. `c2_g2_pure`); both findings are preserved explicitly without hiding either.

## 6. Artifacts and reproducibility

| Artifact | Path (non-clickable reference) | SHA-256 | Generated by Run | Verified |
|---|---|---|---|---|
| Aggregate Colab summary JSON | Drive `MyDrive/litho_exp0004/outputs/exp0004_colab_summary.json` | `0ded8103b386d64041415019588d7bed54701bc34035a139a73844e92082c470` | Cell 7 (`RUN-EXP-0004-001`–`010`) | Yes |
| Gate 1 `b0` eval JSON | Drive `.../pilot_128/b0_test_eval.json` | `410cfb69d924a65b5a795be7049dc2520127b31ba57ffd23226421c5ad3e3398` | `RUN-EXP-0004-001` | Yes |
| Gate 1 `b2` eval JSON | Drive `.../pilot_128/b2_test_eval.json` | `c90ee04e6160b7690fc883490dcc3c77036e76c923d50cebdc398331c77f95f6` | `RUN-EXP-0004-002` | Yes |
| Gate 1 `c2_l0` eval JSON | Drive `.../pilot_128/c2_l0_test_eval.json` | `4f1c9f340b44d8e1f8571ef5c01244769d73ec3fd1123f5d854772d31302b590` | `RUN-EXP-0004-003` | Yes |
| Gate 1 `c2_g2` eval JSON | Drive `.../pilot_128/c2_g2_test_eval.json` | `1cff6074d156cbd27b866be2aeaebb2fd71d0e7c53fd796aa522dea03da096ba` | `RUN-EXP-0004-004` | Yes |
| Gate 1 `direct_cnn` eval JSON | Drive `.../pilot_128/direct_cnn_test_eval.json` | `00583af57e31294da7b117fa747e2a5b7f5277a6973e7a3152b9b5295d838cae` | `RUN-EXP-0004-005` | Yes |
| Gate 2 `w5_resist_pure/b0` eval JSON | Drive `.../w5_resist_pure/b0_test_eval.json` | `d510d31890c7eea9148a99c4d26c81cfc3b3f6b17f58116d18e1fbca71b7e651` | `RUN-EXP-0004-006` | Yes |
| Gate 2 `w5_resist_sigmoid/b0` eval JSON | Drive `.../w5_resist_sigmoid/b0_test_eval.json` | `2393379f4ae8fb541b7878b6efad99b1dc1de169672f1a27ce303f38efee5d4d` | `RUN-EXP-0004-007` | Yes |
| Gate 2 `w5_resist_pure/c2_g2` eval JSON | Drive `.../w5_resist_pure/c2_g2_test_eval.json` | `a53544f398a6b0da7300b4245d86afc8bba1e611128bfad32755a13d0aab032c` | `RUN-EXP-0004-008` | Yes |
| Gate 2 `w5_resist_sigmoid/c2_g2` eval JSON | Drive `.../w5_resist_sigmoid/c2_g2_test_eval.json` | `f4646a51af39394f1f2fc64609e25264c99093dcfaafd3994ab1e59b920f2a4c` | `RUN-EXP-0004-009` | Yes |
| Gate 2 `w5_resist_direct/direct_cnn` eval JSON | Drive `.../w5_resist_direct/direct_cnn_test_eval.json` | `88e7e6097410edf3361196cf5cc95c2b7c2bebc0d8dfcb0e19b78c018c906a1f` | `RUN-EXP-0004-010` | Yes |

- **Reproduction instructions/reference:** Checkout `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` on `feat/fd-gnn-alt1-alt4-g2-exp0004`, stage `metalset_pilot_1400.tar` (`payload_sha256: ef18dc21...`), and execute `notebooks/exp0004_colab_runner.ipynb` Cells 1–7 on a CUDA GPU (all checkpoints and training metric SHA-256s are logged in `06_Experiments/EXP-0004/Run_Log.md`).
- **Independent rerun/review:** Pending project-lead review and optional 3-seed confirmatory rerun (`42`, `123`, `456`).
- **Metric recomputation check:** All 10 test evaluation JSON metrics were cross-checked directly against Colab Cell 7 stdout screenshot (`final_step_169.png`) and downloaded raw Drive JSON files (`0` discrepancies).

## 7. Follow-on records

- **Candidate `EV-ID`s to verify:** None created automatically; project lead may optionally draft a bounded `EV-####` after independent 3-seed confirmation and review.
- **Hypothesis state-change proposal:** None (`hypothesis_ids: []`).
- **Method state-change proposal:** Advance `METHOD-0003` from `method_state: specified` $\to$ `method_state: tested` (keeping `lifecycle_status: draft`, `authority_scope: candidate-method-only`; NOT `selected`).
- **Physics Constraint state-change proposal:** None (`physics_constraint_ids: []`).
- **Required `ADR-ID`:** None required yet per `ADR-0003` (candidate testing complete; a strategic ADR is required only if the project lead later promotes `METHOD-0003` or a hybrid `FD-GNN` aerial + shift-equivariant resist stage into the persistent project Method).
- **Core-change proposal, if any (cannot be applied from this file):** None.

## 8. Review checklist

- [x] Observations and interpretations are separate.
- [x] All deviations and invalid runs are disclosed.
- [x] Preregistered and post-hoc metrics are separated.
- [x] Artifact paths and hashes resolve.
- [x] Claims remain within the experiment's validity boundary.
- [x] State changes occur in their canonical registers/records.
- [x] No Experiment result directly edits Core.
