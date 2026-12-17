---
schema_version: "1.0"
id: EXP-0004
type: experiment-plan
title: "METHOD-0003 FD-GNN (Alt 1 + Alt 4 SOCS-FFT + Shift-Invariant G2) Real-Data Feasibility and W1–W6 Validation on DATA-0001"
lifecycle_status: active
authority_class: working
authority_scope: preregistration-only
created_by: ai
content_origin: ai-assisted
created_at: 2026-12-15
updated_at: 2026-12-16
owner: project-lead
review_status: approved
reviewed_by: project-lead
approved_by: project-lead
approval_ref: "Project-lead explicit approval on 2026-12-16 (PKT-0004 split + EXP-0004/Plan.md freeze + Tier 2 Colab Pro L4 GPU Gate 1 execution)"
approval_status: approved
core_alignment: pass
experiment_state: preregistered
plan_frozen_at: 2026-12-16
source_ids: [SRC-0014, SRC-0015, SRC-0016, SRC-0017, SRC-0018]
data_ids: [DATA-0001]
evidence_ids: [EV-0007]
physics_constraint_ids: []
pc_ids: []
hypothesis_ids: []
method_ids: [METHOD-0003]
decision_ids: []
supersedes:
superseded_by:
exclude_from_synthesis: false
---

# `EXP-0004`: `METHOD-0003` FD-GNN (`Alt 1` + `Alt 4` `SOCS-FFT` + Shift-Invariant `G2`) Real-Data Feasibility and `W1`–`W6` Validation — Preregistered Plan

> **Authorization Gate (`AGENTS.md` §11):** This Plan is **approved and frozen** (`experiment_state: preregistered`, `approval_status: approved`, `plan_frozen_at: 2026-12-16`) following $13/13$ Gate 0 unit/plumbing/dry-run verification PASS (`tests/test_fd_gnn_physics.py`) and explicit project-lead sign-off recorded in Section 8. Any post-freeze deviation must be appended to `06_Experiments/EXP-0004/Run_Log.md` without rewriting this Plan. Per `ADR-0003`, `EXP-0004` evaluates candidate `METHOD-0003` without selecting a persistent project Method or modifying `00_Project_Core/`.

## 1. Research Questions and Governance Linkage

- **Q1 — Physics, Symmetry, and `W1`–`W4`/`W6` Verification:** Does the implemented `METHOD-0003` primary bundle (`Alt 1` Dual-Stream MPNN + bidirectional $D_q$ 4-point trispectrum $\tau_{k,l}^{(t)}$ + Shift-Invariant `G2` Encoder $\beta$ + $2\times$ frequency zero-padded `Alt 4` `SOCS-FFT`) empirically satisfy exact $0\Delta$ mode shift-invariance, exact $1\Delta$ intensity shift-equivariance, exact global-phase and polarity invariance ($A \mapsto e^{i\phi_0}A$ and $M \mapsto -M$), non-trivial relative-phase sensitivity even when $A(q) = 0$, strict realness and nonnegativity ($I(x) \ge 0$), finite Wirtinger gradients, and superior held-out generalization over the symmetry-breaking `B2` baseline (`Attn+Max`)?
- **Q2 — Fixed-Optics Sanity Check (`W5`) and Global Context (`NA-0012`) on `litho`:** On family-disjoint held-out masks from `DATA-0001` (`litho`, treated provisionally as an unverified grayscale aerial-intensity proxy per `EV-0007`), does mask-conditioned `METHOD-0003` (`C2-L0`, `C2-G1`, `C2-G2`) significantly beat the mask-independent static `SOCS-FFT` baseline `B0` and remain competitive with a parameter-comparable `DirectCNN` spatial surrogate across accuracy, spectral error $E(q)$, edge/contour behavior, and shifted-mask robustness? Does Shift-Invariant `G2` improve over `L0` (and `G1`) under matched splits, rank $R$, and $T = 2$ rounds?
- **Q3 — Conditional `W5` Nonlinearity Probe on `resist`:** Under fixed optical conditions in thin-mask Hopkins imaging, the physical TCC is mask-independent (`W5`), so `B0` may already approach ceiling accuracy on `litho`. When targeting the nonlinear `resist` channel of `DATA-0001`, does mask-conditioned `C2-G2` demonstrate a clearer advantage over `B0` under **both** (a) pure `SOCS-FFT` and (b) `SOCS-FFT` + learnable 2-scalar shift-equivariant sigmoid calibration $\sigma(a\,I(x) + c)$?
- **Linked `HYP-ID`s:** `[]` — method-local real-data feasibility and `W1`–`W6` validation under `METHOD-0003`, pending project-lead approval of method-local linkage without creating a premature `HYP-0004` (following the `EXP-0003` precedent; `HYP-0001`–`HYP-0003` are not repurposed).
- **Linked `METHOD-ID`s:** `METHOD-0003` (`method_state: specified`, candidate/draft only; `METHOD-0001` and `METHOD-0002` remain independent).
- **Linked `PC-ID`s:** `[]` (no registered `PC-####` exists; `SOCS-FFT` nonnegativity and `Alt 1` shift-equivariance are structural architectural properties, not a post-prediction physical constraint record).
- **Exact Core requirements addressed (`00_Project_Core/Research_Requirement.md`):** §1 (end-to-end one-pass forward surrogate), §2 (neural representation capability), §3 (spatial-frequency and edge behavior consistency), §5 (inference latency and memory), §6 (limited-data feasibility via the $1{,}000$-sample pilot subset), and §8 (MSE, SSIM, contour error, frequency response, and computational efficiency). Strictly excludes `ILT`, mask optimization, mask generation, and gradient trust certification.
- **Decision this experiment may inform:** Whether `METHOD-0003` (`Alt 1` + `Alt 4` + `G2`) warrants scale-up to $256 \times 256$ / full `DATA-0001` or investment in physics-rich (`M3D` thick-mask / variable-$\alpha$) datasets, versus pivoting to `B0` or another candidate. Does **not** itself promote `METHOD-0003` to `selected` (any strategic selection requires a separate accepted ADR).

## 2. Experimental Design, Model Matrix, and Ordered Gates

- **Experimental unit:** One 4-way matched MetalSet sample `(pixelILT, litho, resist, printed)` from `DATA-0001`, decoded to single-channel `float32` in $[0, 1]$ and deterministically resized (`area`/`bilinear`, frozen in YAML config) to $128 \times 128$ (primary pilot) or $256 \times 256$ (conditional scale-up).
- **Independent variables:**
  1. Model architecture (`B0`, `B2`, `C2-L0`, `C2-G1`, `C2-G2`, `DirectCNN`);
  2. Renderer mode (`Alt 4` $2\times$ zero-padded `SOCS-FFT` vs. `W3` `SparsePairRenderer` diagnostic on identical learned modes);
  3. Target channel and calibration head (`litho` in Gate 1; `resist` with pure `SOCS-FFT` vs. `SOCS-FFT` + learnable scalar shift-equivariant sigmoid head in Gate 2).
- **Dependent variables:** Spatial accuracy (`MSE`, `NMSE`, `SSIM`), edge/contour error, difference-frequency spectral error $E(q)$, $1\Delta$ shift-equivariance error, global-phase invariance error, relative-phase sensitivity, physical validity (Hermitian residual, imaginary leakage, negative-intensity rate), topology diagnostics ($C_2^{\mathrm{full}}$, $C_2^{\setminus\{0\}}$, $C_2^{\mathrm{energy}}$), and computational cost (peak GPU VRAM, $\mathrm{ms/img}$, parameter count).
- **Controlled variables (held identical across all models within a gate):** Exact frozen relative-path CSV manifests, image resolution ($128 \times 128$ pilot: $K_{\mathrm{cut}} = 16$, $R = 12$, $T = 2$, $2\times$ zero-padding; $256 \times 256$ scale-up: $K_{\mathrm{cut}} = 24$, $R = 12$, $T = 2$), fixed circular pupil disk $\mathcal{K}_{\mathrm{pupil}}$ and symmetric multi-scale offset stencil $\mathcal{P}$, primary training loss (`MSE`), optimizer (`AdamW`), learning-rate schedule, batch size, epoch limit, seeds, and metric implementations (`src/fd_gnn/metrics.py`).
- **Model matrix (`src/fd_gnn/models.py`):**
  - **Baselines:**
    - `B0` (`StaticSOCSBaseline`): Learnable mask-independent static modes $b_r(k) \in \mathbb{C}^{N \times R}$ + `Alt 4` `SOCS-FFT` (mandatory `W5` fixed-optics sanity check).
    - `B2` (`NaiveAttnMaxFDGNN`): 2-round MP on raw $[\operatorname{Re}, \operatorname{Im}]$ channels with softmax `attn` + coordinate-wise `max` (controlled `W1`/`W2` ablation baseline).
    - `DirectCNN` (`DirectCNNBaseline`): Compact 4-block residual spatial CNN/UNet-lite with comparable parameter count ($8\,\mathrm{GB}$ VRAM friendly).
  - **Treatment / `METHOD-0003` variants:**
    - `C2-L0` (`FDGNNModel`, `global_context="none"`): `Alt 1` Dual-Stream MPNN + bidirectional $D_q$ trispectrum + `Alt 4` `SOCS-FFT`, local-only.
    - `C2-G1` (`FDGNNModel`, `global_context="g1"`, optional comparator): `Alt 1` + `ShiftInvariantG1Encoder` + `Alt 4` `SOCS-FFT`.
    - `C2-G2` (`FDGNNModel`, `global_context="g2"`): `Alt 1` + `ShiftInvariantG2Encoder` (Encoder $\beta$) + `Alt 4` `SOCS-FFT` (primary candidate bundle).
  - **Ablations & diagnostics:**
    - `W3` sparse-renderer diagnostic (`SparsePairRenderer`): Compares sparse-$\mathcal{P}$ rendering against `Alt 4` `SOCS-FFT` on the exact same learned $b_r(k; M)$ (plus exact reproduction of the `Check M5` $N = 4$ counterexample $I_{\mathcal{P}}(2) = -0.25 < 0$).
    - Gate 2 `resist` head comparison: Pure `SOCS-FFT` (`resist_sigmoid_head=False`) vs. `SOCS-FFT` + learnable 2-scalar shift-equivariant sigmoid calibration $\hat{I}_{\mathrm{resist}}(x) = \sigma(a\,I_{\mathrm{SOCS}}(x) + c)$ (`resist_sigmoid_head=True`).
- **Ordered execution gates:**
  1. **Gate 0 (Phase B — Physics, Symmetry & Plumbing Verification; no Phase C training):** Run `tests/test_fd_gnn_physics.py` covering (i) $0\Delta$ mode shift-invariance and $1\Delta$ intensity shift-equivariance of `C2-G2` ($< 10^{-5}$) vs. `B2` violation ($> 10^{-2}$), (ii) global-phase invariance ($\phi_0 = 0.73$ and polarity flip $\phi_0 = \pi$, $< 10^{-5}$), (iii) anti-holonomy relative-phase sensitivity on odd-harmonic ($A(\text{even}) = 0$) and phase-scrambled identical-$\lvert A \rvert$ masks ($> 10^{-4}$), (iv) `Alt 4` `SOCS-FFT` physical validity (Hermitian residual $< 10^{-6}$, imaginary leakage $< 10^{-6}$, $I(x) \ge 0$, `pad_factor=2` vs. `pad_factor=1` consistency, and exact $N = 4$ `W3` counterexample $I_{\mathcal{P}}(2) = -0.25$), (v) guarded edge cases ($d_k = 0$, $\lvert A(k) \rvert = 0$, $\lvert p_{k,l} \rvert = 0$, tied-modulus `soft-modulus` smoothness) and finite nonzero Wirtinger gradients for all trainable parameters, and (vi) 2-sample real MetalSet dry run on `litho` and `resist` with zero `NaN`/`Inf`.
  2. **Gate 1 (Phase C — Primary `litho` Aerial Validation; REQUIRES PLAN APPROVAL):** Train and evaluate `B0`, `B2`, `C2-L0`, `C2-G2`, and `DirectCNN` (plus optional `C2-G1` and `W3` sparse-renderer diagnostic) on `pilot_train.csv` / `pilot_val.csv` / `pilot_test.csv` at $128 \times 128$ (`configs/exp0004_pilot_128.yaml`, target `litho`), including unshifted and circularly shifted ($\Delta \in \mathbb{Z}^2$) test evaluations. Conditional scale-up to $256 \times 256$ (`configs/exp0004_pilot_256.yaml`, $K_{\mathrm{cut}} = 24$) or full splits occurs only after Gate 1 review.
  3. **Gate 2 (Phase C — Conditional `W5` `resist` Nonlinearity Probe; REQUIRES PLAN APPROVAL):** Triggered following Gate 1 (especially if `B0` saturates `litho`, i.e., `B0` test `NMSE` $< 1\%$ or `C2-G2` gain over `B0` $< 5\%$). Runs `configs/exp0004_w5_resist_probe.yaml` on `target_channel="resist"` at $128 \times 128$ comparing `B0`, `C2-G2`, and `DirectCNN` under **both** pure `SOCS-FFT` (`resist_sigmoid_head=False`) and `SOCS-FFT` + learnable scalar shift-equivariant sigmoid calibration (`resist_sigmoid_head=True`).
- **Seeds and randomization:** Deterministic split (`seed=42`) and initial single-seed screening (`seed=42`) across the model matrix in Gate 1 and Gate 2; confirmatory 3-seed replication (`42`, `123`, `456`) for the top two models if compute budget permits and gaps are borderline.

## 3. Data and Simulator Freeze

- **`DATA-ID`:** `DATA-0001` (`MetalSet` external candidate; `data_state: registered`, `review_status: unreviewed`, `split_state: exp0004-manifests-frozen`).
- **Simulator/tool and version:** Pre-rendered external PNG archive (`pixelILT`, `litho`, `resist`, `printed`). Per `EV-0007`, the exact simulator version, physical units, dose, resist threshold, and optical conditions $\alpha$ of the local PNGs remain **unverified and absent**. All runs represent a **single implicit optical condition** only; no calibrated physical units or condition-generalization claims are permitted.
- **Verified inventory and unmatched filtering (`scripts/audit_metalset.py`, 2026-12-15):**
  - Directory PNG counts: `pixelILT` $16{,}472$, `litho` $16{,}423$, `resist` $16{,}422$, `printed` $16{,}422$ ($0$ non-PNG files); `glp` $16{,}472$ `.glp` files.
  - **Exact 4-way matched intersection:** $16{,}422$ quadruples (union $16{,}472$).
  - **Excluded unmatched stems ($50$ total):** $49$ `pixelILT`-only stems (`cell1044`–`cell1048`, `cell10449`–`cell10492`) and $1$ `pixelILT+litho`-only stem (`cell10448`) missing `resist` and `printed`.
- **Canonical geometry family grouping (`glp_d4_translation_canonical_sha256`):**
  - Stem naming inspection established that $100\%$ of the $16{,}422$ matched stems use flat sequential identifiers (`cell0`–`cell16753`, $332$ index gaps, uniform `CNAME Temp_Top`, `LEVEL M1`) with zero family-prefix delimiters.
  - Parsing `.glp` polygon geometry ($0$ unknown GLP directives) uncovered $14{,}293$ unique exact layouts ($1{,}185$ exact-duplicate groups covering $3{,}314$ samples, or $20.18\%$) plus $222$ additional 2D-translation/$D_4$-symmetry groups ($1{,}015$ samples), yielding **$13{,}983$ canonical $D_4$+translation families** ($1{,}232$ multi-member families covering $3{,}671$ samples, or **$22.35\%$ duplicate/symmetry catch**, maximum family size $63$).
  - Grouping splits by canonical $D_4$+translation `family_id` eliminates both exact-duplicate leakage and translated/dihedral-copy leakage into shift-equivariant models.
- **Frozen portable relative-path manifests and SHA-256 table (`06_Experiments/EXP-0004/manifests/manifest_audit.json`):**
  - CSV schema: `stem,mask_relpath,litho_relpath,resist_relpath,printed_relpath,family_id` (verified forward-slash relative paths only; $0$ backslashes, $0$ drive letters).
  - Full split uses `seed=42` ($80\% / 10\% / 10\%$ target fractions grouped by `family_id`); pilot splits draw $1$ representative per unique family deterministically inside each full split (`pilot_seeds` `43` / `44` / `45`), eliminating intra-pilot duplication while preserving strict subset membership.

| Manifest | Rows | Unique Families | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| `06_Experiments/EXP-0004/manifests/full_train.csv` | $13{,}138$ | $11{,}234$ | $1{,}545{,}751$ | `7ac462eadfde5c08c66e6238d11dab36a426230efff9a8e43485131df887c127` |
| `06_Experiments/EXP-0004/manifests/full_val.csv` | $1{,}642$ | $1{,}417$ | $193{,}120$ | `c6a936c635e718bf5ea8d985539b6f507f43a3b1d9827cec0b2a000fc6fa4717` |
| `06_Experiments/EXP-0004/manifests/full_test.csv` | $1{,}642$ | $1{,}332$ | $193{,}125$ | `d20175d2116bfdfe541845b5ded8196b5fa7009d5005121119e7ddf5aa94cb9e` |
| `06_Experiments/EXP-0004/manifests/pilot_train.csv` | $1{,}000$ | $1{,}000$ | $117{,}423$ | `bcb60efc17f38ebcbe7660d4b4281415387f62cdbdc4cec925de0cfdead04b76` |
| `06_Experiments/EXP-0004/manifests/pilot_val.csv` | $200$ | $200$ | $23{,}493$ | `217944800f7313f53c0e2ca9ac196919242cc134cac0d5f1f5ab44db0d1b66cc` |
| `06_Experiments/EXP-0004/manifests/pilot_test.csv` | $200$ | $200$ | $23{,}598$ | `c848820d585f5d08cede485945180e82dc0a2d696f1df4c087ebaaf92ba8fc02` |

- **100-quadruple sampled pixel statistics (`sampling_seed=52`, $0/400$ corrupt, all $2048 \times 2048$, mode `L`, 1-channel `uint8`):**
  - `pixelILT`: `uint8` $[0, 255]$ ($[0.0, 1.0]$), mean $23.1251$ ($0.0907$), std $73.2266$ ($0.2872$), $2$ unique values ($\{0, 255\}$, binary, $0.00\%$ intermediate).
  - `litho`: `uint8` $[0, 130]$ ($[0.0, 0.5098]$; prior full audit $[0, 149]$), mean $8.3065$ ($0.0326$), std $15.1926$ ($0.0596$), $131$ unique values ($82$–$131$ per image, mean $96.58$), $45.69\%$ intermediate pixels ($1\text{–}254$).
  - `resist`: `uint8` $[0, 255]$ ($[0.0, 1.0]$), mean $6.1561$ ($0.0241$), std $34.4944$ ($0.1353$), $256$ unique values ($254$–$256$ per image, mean $255.77$), $12.61\%$ intermediate pixels ($1\text{–}254$).
  - `printed`: `uint8` $[0, 255]$ ($[0.0, 1.0]$), mean $5.9361$ ($0.0233$), std $38.4509$ ($0.1508$), $2$ unique values ($\{0, 255\}$, binary, $0.00\%$ intermediate).
  - Cross-channel distinction: `resist` vs. `printed` exact match $0/100$ (mean absolute difference $1.7848$ `uint8`); `litho` vs. `resist` mean absolute difference $9.5395$ `uint8`.
- **OOD / generalization splits:** Disjoint canonical $D_4$+translation `family_id` groups in validation and test measure unseen mask-family generalization; integer circular shifts $\Delta \in \mathbb{Z}^2$ on the test set probe translational equivariance. Process-condition OOD ($\alpha$) is unavailable in `DATA-0001`.
- **Leakage checks (verified in `manifest_audit.json`):** `cross_split_family_overlap == 0` (`train_vs_val = 0`, `train_vs_test = 0`, `val_vs_test = 0` for both full and pilot), `cross_split_stem_overlap == 0`, and `pilot_subset_of_full_verified == true`.
- **Sample budget:** Primary pilot uses $1{,}000 / 200 / 200$ unique-family matched samples ($128 \times 128$ primary, $256 \times 256$ optional scale-up); full-split training ($13{,}138 / 1{,}642 / 1{,}642$) is reserved for Tier 2/3 escalation only after pilot review.

## 4. Metrics and Preregistered Decision Thresholds

All evaluation metrics are implemented in pure PyTorch in `src/fd_gnn/metrics.py` (zero `scikit-image` dependency).

| Metric | Exact Implementation | Aggregation | Direction | Preregistered Threshold / Target | Role |
|---|---|---|---|---|---|
| `MSE` | Mean squared pixel error on $[0, 1]$ | Mean over test set | Lower is better | Primary training loss & accuracy comparator | Primary |
| `NMSE` | $\lVert \hat{I} - I \rVert_2^2 / (\lVert I \rVert_2^2 + \epsilon)$ | Mean & median over test set | Lower is better | `C2-G2` $\ge 10\%$ relative reduction vs. `B0` to justify mask conditioning | Primary |
| `SSIM` | Pure-PyTorch $11 \times 11$ Gaussian SSIM on $[0, 1]$ | Mean over test set | Higher is better | Report alongside `NMSE`; no regression vs. `B0` | Primary |
| Edge / Contour Error | Sobel gradient $L_1$ + mid-threshold contour IoU / MAE | Mean over test set | Lower $L_1$/MAE; higher IoU | Core Req §3/§8 edge consistency check | Primary behavior |
| Difference-Frequency Error $E(q)$ | Spectral MSE / relative $L_2$ of $\widehat{I}(q)$ binned by $\lVert q \rVert_2$ | Mean & radial profile | Lower is better | Core Req §3/§8 spatial-frequency consistency | Primary behavior |
| $1\Delta$ Shift-Equivariance Error | $\lVert I(\mathcal{T}_\Delta M) - \mathcal{T}_\Delta I(M) \rVert_2 / (\lVert I(M) \rVert_2 + \epsilon)$, $\Delta \in \mathbb{Z}^2$ | Max & mean over shifts | Lower is better | $< 10^{-5}$ for `C2-*`/`B0`; confirm $> 10^{-2}$ for `B2` | Gate 0 pass/fail & Gate 1 |
| Global-Phase Invariance Error | $\lVert I(e^{i\phi_0}A) - I(A) \rVert_\infty$ ($\phi_0 = 0.73$ and $\phi_0 = \pi$) | Max over batch | Lower is better | $< 10^{-5}$ for `C2-*`/`B0` | Gate 0 pass/fail |
| Relative-Phase Sensitivity | Output diff on odd-harmonic ($A(\text{even}) = 0$) & phase-scrambled identical-$\lvert A \rvert$ masks | Min / mean over test pairs | Nonzero ($> 0$) | $> 10^{-4}$ for `C2-*` (confirms no holonomy collapse) | Gate 0 pass/fail |
| Physical Validity | Hermitian residual, $\max_x \lvert \operatorname{Im} I(x) \rvert$, $\mathbb{P}(I(x) < 0)$, $\min_x I(x)$ | Worst-case over batch/test | Residual $\to 0$; $\min_x I \ge 0$ | Residual $< 10^{-6}$, imag $< 10^{-6}$, $\mathbb{P}(I < 0) = 0$ for `Alt 4` | Gate 0 pass/fail & `W3` |
| Topology & Hub Diagnostics | $C_2^{\mathrm{full}}$, $C_2^{\setminus\{0\}}$, $C_2^{\mathrm{energy}}$, $N$, $\lvert\mathcal{P}\rvert$, $\lvert\mathcal{Q}\rvert$, $D_q$ multiplicity | Graph summary | Diagnostic | Confirm high $D_q$ multiplicity & non-star $C_2^{\setminus\{0\}}$ | `W4` diagnostic |
| Computational Cost | Peak GPU VRAM ($\mathrm{MiB}$/$\mathrm{GiB}$), latency ($\mathrm{ms/img}$, batch $1$ & $16$), param count | Median over timed passes | Lower is better | Fit $\le 6.5\,\mathrm{GB}$ VRAM at $128 \times 128$ on Tier 1 | Core Req §5/§8 |

- **Primary decision rule:**
  1. **Gate 0:** $100\%$ pass on all 6 physics/symmetry/dry-run test groups is mandatory before launching Phase C.
  2. **Gate 1 (`litho`):** `Alt 1` + `Alt 4` + `G2` resolves `W1`–`W4`/`W6` practically if `C2-G2` maintains $< 10^{-5}$ shift-equivariance error AND achieves lower test `NMSE` (both unshifted and shifted) than `B2`. Mask conditioning is empirically supported on `litho` only if `C2-G2` reduces held-out test `NMSE` by $\ge 10\%$ relative to fixed-optics `B0` without prohibitive latency/VRAM degradation.
  3. **Gate 2 (`resist` `W5` probe):** If `B0` saturates `litho`, mask conditioning is empirically supported for nonlinear resist modeling if `C2-G2` achieves $\ge 10\%$ relative test `NMSE` reduction (and improved contour IoU/MAE) over `B0` under pure `SOCS-FFT` and/or `SOCS-FFT` + learnable scalar shift-equivariant sigmoid calibration.
- **Rejection / pivot rule:** If `C2-G2` fails to beat `B0` by the preregistered margin on both `litho` and `resist` (and underperforms `DirectCNN` at comparable budget), record the negative result honestly in `Result.md` and pivot either to static `B0` + downstream modeling or to acquiring nonlinear `M3D`/variable-$\alpha$ data rather than tuning post-hoc.
- **Inconclusive rule:** Mark inconclusive if runs hit compute/VRAM limits before convergence, suffer unresolved numerical instability, or show a $< 10\%$ relative difference with overlapping multi-seed variance.
- **Multiple-comparison / statistical treatment:** Primary pilot screening reports single-seed (`42`) metrics across the fixed test set ($200$ images) with per-sample dispersion (mean $\pm$ std across test masks); confirmatory comparison between the top two candidates uses 3 seeds (`42`, `123`, `456`) with paired per-mask difference analysis.
- **Allowed diagnostic metrics:** Cross-mask $g_M$ shuffle sensitivity test (for `G1`/`G2`), `W3` `SparsePairRenderer` vs. `SOCSFFTRenderer` discrepancy on identical modes, radial $E(q)$ error curves, and aggregate effective-kernel norms (never individual-channel $b_r$ matching due to $U(R)$ mode unidentifiability).

## 5. Implementation Freeze

- **Code repository / branch:** Current Git working-tree root, branch `feat/fd-gnn-alt1-alt4-g2-exp0004`.
- **Code revision:** Exact Git commit SHA and dirty-tree status to be captured in `Run_Log.md` at the start of every run.
- **Core modules:** `src/fd_gnn/{__init__,fft_ops,graph_builder,layers,global_context,models,dataset,metrics,train,evaluate}.py` and `tests/test_fd_gnn_physics.py`.
- **Frozen configuration paths (SHA-256 recorded in `Run_Log.md` per run):**
  - `configs/exp0004_pilot_128.yaml` — $128 \times 128$ primary pilot ($K_{\mathrm{cut}} = 16$, $R = 12$, $T = 2$, `litho`, `pilot_*.csv`)
  - `configs/exp0004_pilot_256.yaml` — $256 \times 256$ scale-up config ($K_{\mathrm{cut}} = 24$, $R = 12$, $T = 2$, `litho`)
  - `configs/exp0004_w5_resist_probe.yaml` — $128 \times 128$ Gate 2 `W5` `resist` probe (`target_channel="resist"`, testing both `resist_sigmoid_head=False` and `resist_sigmoid_head=True`)
- **Environment / dependency specification:** `pyproject.toml` and `requirements.txt` (`torch`, `numpy`, `pillow`, `pyyaml`). Exact Python version, `torch.__version__`, CUDA version, and GPU model must be logged in `Run_Log.md`.
- **Numerical precision:** All FFTs, 4-point trispectrum contractions, equivariant complex layers, and `SOCS-FFT` rendering run strictly in `float32` / `complex64` (`fp16` complex disabled under AMP); Gate 0 verification may also exercise `float64` / `complex128`.
- **Determinism controls:** Fixed RNG seeds (`torch`, `numpy`, Python `random`), deterministic manifest ordering, seeded DataLoader workers; any nondeterminism in GPU scatter-add is measured and recorded.
- **Portable launch commands (zero hardcoded absolute paths):**
  - Gate 0: `pytest tests/test_fd_gnn_physics.py` (or `python tests/test_fd_gnn_physics.py`)
  - Gate 1 / Gate 2 training: `python -m fd_gnn.train --config <CONFIG_YAML> --data-root <METALSET_ROOT> --model <b0|b2|c2_l0|c2_g1|c2_g2|direct_cnn>` (append `--smoke-test` for 2-sample plumbing dry run)
  - Evaluation: `python -m fd_gnn.evaluate --config <CONFIG_YAML> --data-root <METALSET_ROOT> --checkpoint <CKPT_PATH>`

## 6. 3-Tier Compute Escalation Policy, Budget, Artifacts, and Stopping

### 6.1 3-Tier Compute Escalation Policy

| Tier | Hardware / Environment | Launch Interface | Scope & Budget Cap | Escalation Trigger |
|---|---|---|---|---|
| **Tier 1 (Local)** | Local Windows workstation, NVIDIA RTX 4060 ($8\,\mathrm{GB}$ VRAM) | Local CLI (`python -m fd_gnn.train ...`) | Gate 0 tests + $128 \times 128$ pilot (`1,000 / 200 / 200`); hard cap $\le 45\,\mathrm{min}$ wall-clock per model or $50$ epochs; target peak VRAM $\le 6.5\,\mathrm{GB}$ | Exceeds $45\,\mathrm{min}$/model before convergence, OOM at batch size $\ge 4$, or progressing to multi-seed / $256 \times 256$ |
| **Tier 2 (Colab)** | Google Colab GPU (T4 / L4 / A100) | `notebooks/exp0004_colab_runner.ipynb` (clones branch, mounts Drive / stages subset, installs deps, runs tests & CLI) | Full Gate 1 $128 \times 128$ sweep, Gate 2 `resist` probe, and $256 \times 256$ pilot ($K_{\mathrm{cut}} = 24$) | Colab session disconnects/timeouts before multi-seed or full-dataset completion |
| **Tier 3 (Advisor Server)** | Advisor Linux GPU server | Identical YAML CLI (`python -m fd_gnn.train --config ... --data-root ...`) | Unattended multi-seed confirmatory runs, $256 \times 256$ scale-up, and full `full_train.csv` / `full_val.csv` / `full_test.csv` runs | Stop after preregistered confirmatory matrix completes |

### 6.2 Run Budget, Stopping, and Artifacts

- **Maximum planned pilot runs:** Up to $12$ formal training runs across Gate 1 (`b0`, `b2`, `c2_l0`, `c2_g1`, `c2_g2`, `direct_cnn`) and Gate 2 (`b0`, `c2_g2`, `direct_cnn` $\times$ pure vs. sigmoid calibration), plus inference-only diagnostic evaluations (`W3` sparse renderer, shifted test set, cross-mask $g_M$ shuffle).
- **Early-stop rule:** Stop a model run if validation `NMSE` does not improve for $15$ consecutive epochs after epoch $10$, or upon reaching the $50$-epoch / $45\,\mathrm{min}$ Tier 1 cap.
- **Safety / invalidity stop rule:** Immediately stop and record as `failed` or `stopped` (never delete or hide failed runs) upon any `NaN`/`Inf` in loss, activations, or gradients; GPU OOM after batch-size floor; detected `family_id` leakage (`cross_split_family_overlap > 0`); or any Gate 0 physics/symmetry test failure.
- **Expected artifact paths:**
  - `06_Experiments/EXP-0004/Plan.md` (this preregistered plan)
  - `06_Experiments/EXP-0004/manifests/{full,pilot}_{train,val,test}.csv` and `manifest_audit.json`
  - `06_Experiments/EXP-0004/Run_Log.md` (append-only immutable run ledger created upon first approved Phase C run, assigning `RUN-EXP-0004-###`, recording exact commands, Git SHA, YAML hash, manifest hashes, hardware/software versions, wall time, VRAM, deviations, and failures)
  - `06_Experiments/EXP-0004/Result.md` (objective metric tables strictly separated from interpretation)
  - Model checkpoints (`*.pt`, `*.pth`) and large run directories (`runs/`, `checkpoints/`): **gitignored** (never committed to Git); stored on local/Colab/server workspace with SHA-256 hashes and JSON metric outputs logged in `Run_Log.md`.

## 7. Risks, Validity, and Core Compatibility

- **Known confounders:** Quantization of `DATA-0001` `litho` PNGs (`uint8` $[0, 130]$ in 100-quadruple audit / $[0, 149]$ in prior full audit per `EV-0007`), spatial resizing from $2048 \times 2048$ to $128 \times 128$ / $256 \times 256$, and capacity differences across `B0`, `B2`, `C2-*`, and `DirectCNN` (mitigated by reporting exact parameter counts, memory, and latency alongside accuracy).
- **Threats to internal validity:** Possible near-duplicate layouts differing by sub-polygon perturbations outside exact $D_4$+translation equivalence (mitigated by `glp_d4_translation_canonical_sha256` catching all $22.35\%$ exact/translated/dihedral duplicates across $13{,}983$ families with $0$ cross-split overlap in `manifest_audit.json`); GPU scatter-add nondeterminism; precision drift if AMP is misused on complex tensors (mitigated by strict `float32`/`complex64` enforcement).
- **Threats to external validity:** Single implicit optical condition (no $\alpha$ in `DATA-0001`), unverified physical units/simulator provenance (`EV-0007`), potential thin-mask linearity (`W5`), and downsampled pilot resolution ($128 \times 128$ / $256 \times 256$). Results on `DATA-0001` cannot by themselves claim physical optical calibration or multi-condition generalization.
- **Expected failure modes:** `B0` achieving near-ceiling accuracy on `litho` (explicitly anticipated and tested by Gate 2 `resist` probe); `W3` negative intensity in `SparsePairRenderer` (explicitly isolated as a diagnostic); Tier 1 $8\,\mathrm{GB}$ VRAM limits at $256 \times 256$ (handled via Tier 2/3 escalation).
- **Core compatibility check:** Strictly forward Mask $\to$ Aerial/Resist surrogate; single-pass inference with zero external post-processing; zero `ILT`, mask optimization, mask generation, or gradient trust certification; zero modification to `00_Project_Core/`.

## 8. Freeze Record

- **Plan reviewed by:** `project-lead` (`2026-12-16`)
- **Plan approved by:** `project-lead` (`2026-12-16`)
- **Approval reference:** Project-lead explicit approval via TriBody confirmation gate on `2026-12-16` (approving `PKT-0004` split/verification, freezing `EXP-0004/Plan.md`, and authorizing Tier 2 Google Colab Pro `L4 GPU` Gate 1 execution)
- **Frozen timestamp:** `2026-12-16`
- **Changes after freeze must be recorded in `Run_Log.md`:** yes

## 9. Preregistration Checklist

- [x] Linked Method (`METHOD-0003`, `method_state: specified`) and Data (`DATA-0001`) records exist and preserve candidate/unverified boundaries.
- [x] Portable relative-path manifests and zero-leakage audit protocol are specified under `06_Experiments/EXP-0004/manifests/`.
- [x] Baselines (`B0`, `B2`, `DirectCNN`), ablations (`C2-L0`, `C2-G1`, `C2-G2`, `W3` sparse renderer, Gate 2 pure vs. sigmoid calibration), metrics, and preregistered thresholds are exact.
- [x] Code modules (`src/fd_gnn/`), YAML configs (`configs/exp0004_*.yaml`), Colab runner (`notebooks/exp0004_colab_runner.ipynb`), and Gate 0 physics test suite (`tests/test_fd_gnn_physics.py`) are specified.
- [x] 3-tier compute escalation, stopping rules, and gitignored artifact retention are defined.
- [x] Forward-only Core scope and end-to-end inference boundary are preserved.
- [x] Gate 0 physics/symmetry unit tests and 2-sample dry run verified $100\%$ PASS ($13/13$ tests passed on `2026-12-16`, including `PKT-0004`/`PKT-0004B` AMP/fp32, `weights_only=True`, early-stop, shifted-test, $g_M$-shuffle, pilot packaging, and Colab notebook checks).
- [x] Explicit project-lead review and approval recorded in Section 8 **before** the first Phase C formal training run.
