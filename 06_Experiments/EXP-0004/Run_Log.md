---
schema_version: "1.0"
id: EXP-0004-RUN-LOG
type: experiment-run-log
title: "EXP-0004 Append-Only Run Log (METHOD-0003 FD-GNN on DATA-0001 MetalSet)"
lifecycle_status: active
authority_class: working
authority_scope: append-only-run-history
created_by: ai
content_origin: experiment
created_at: 2026-12-16
updated_at: 2026-12-17
owner: project-lead
review_status: unreviewed
core_alignment: pass
experiment_id: EXP-0004
experiment_state: completed
exclude_from_synthesis: false
---

# `EXP-0004` Run Log

Append entries chronologically. Never rewrite or delete an earlier run entry. Corrections must be new dated entries that identify the corrected record.

## Freeze Baseline (`2026-12-16`)

- **Frozen Plan:** `06_Experiments/EXP-0004/Plan.md` (`plan_frozen_at: 2026-12-16`, `approval_status: approved`, `approved_by: project-lead`)
- **Frozen Plan SHA-256:** `aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`
- **Frozen Config SHA-256:**
  - `configs/exp0004_pilot_128.yaml`: `69428b8e59b4435dca9c4b0adf20fe0471533ec542af0b0780b7353cbd36f9cf`
  - `configs/exp0004_w5_resist_probe.yaml`: `aae556f2cf3294f218353636d9979b6bc06fec65d0821a9a83d2329fdfc15fea`
- **Frozen Pilot Manifest SHA-256 (`DATA-0001`, `cross_split_family_overlap == 0`):**
  - `pilot_train.csv` ($1{,}000$ rows / $1{,}000$ families): `bcb60efc17f38ebcbe7660d4b4281415387f62cdbdc4cec925de0cfdead04b76`
  - `pilot_val.csv` ($200$ rows / $200$ families): `217944800f7313f53c0e2ca9ac196919242cc134cac0d5f1f5ab44db0d1b66cc`
  - `pilot_test.csv` ($200$ rows / $200$ families): `c848820d585f5d08cede485945180e82dc0a2d696f1df4c087ebaaf92ba8fc02`

## RUN-EXP-0004-000 (Gate 0 Pre-Freeze Verification — TriBody `PKT-0004` / `PKT-0004B`)

- Start timestamp: `2026-12-16T23:30:47-08:00`
- End timestamp: `2026-12-16T23:32:30-08:00`
- Operator: Antigravity Hub (independent verification of Codex `gpt-6.3-astra` `PKT-0004`/`PKT-0004B` code hardening)
- Purpose: Gate 0 physics/symmetry/AMP/checkpoint/early-stop/notebook unit verification + 2-epoch `c2_g2` real-data plumbing smoke test + `1,400`-sample pilot tar dry-run audit
- Plan version/frozen hash: Pre-freeze Gate 0 gate check prior to `aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`
- Code revision: Working tree on branch `feat/fd-gnn-alt1-alt4-g2-exp0004` atop `37595257082235e79ef527f7d96d77be00b78d86` (committed in the freeze commit immediately following)
- Configuration path/hash: `configs/exp0004_pilot_128.yaml` (`69428b8e59b4435dca9c4b0adf20fe0471533ec542af0b0780b7353cbd36f9cf`)
- Environment/lockfile hash: `Python 3.8.20`, `torch 2.4.1+cpu` (`D:\project\conda_envs\lithobench\python.exe`), `pyproject.toml`, `requirements.txt`
- `DATA-ID` and manifest/hash: `DATA-0001` (`MetalSet`, read-only external path); `pilot_train.csv` / `pilot_val.csv` / `pilot_test.csv` (see Freeze Baseline above)
- Hardware: Local Windows workstation CPU (`CUDA: False` in `lithobench` env)
- Exact command/runner:
  1. `D:\project\conda_envs\lithobench\python.exe -B tests/test_fd_gnn_physics.py`
  2. `D:\project\conda_envs\lithobench\python.exe -B -m fd_gnn.train --config configs/exp0004_pilot_128.yaml --data-root "<METALSET_ROOT>" --model c2_g2 --output-dir "<TEMP>\hub_verify_pkt0004" --smoke-test`
  3. `D:\project\conda_envs\lithobench\python.exe -B -m fd_gnn.evaluate --config configs/exp0004_pilot_128.yaml --data-root "<METALSET_ROOT>" --model c2_g2 --checkpoint "<TEMP>\hub_verify_pkt0004\c2_g2_best.pt" --split test --max-samples 4 --w3-sparse-diagnostic --out-json "<TEMP>\hub_verify_pkt0004\c2_g2_eval.json"`
  4. `D:\project\conda_envs\lithobench\python.exe -B scripts/pack_metalset_pilot.py --data-root "<METALSET_ROOT>" --dry-run`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0` across all 4 commands (`e1=0 e2=0 e3=0 e4=0`)
- Deviations from Plan: None (plumbing/Gate 0 verification only; no formal training)
- Reason for each deviation: N/A
- Output artifact paths/hashes: Temporary smoke checkpoint `<TEMP>\hub_verify_pkt0004\c2_g2_best.pt` (`sha256: 0d2a708a638cff311d2315e3b0ee37aa53d8eb8bd7d6eb6974998d14f7806e09`, non-persistent temp artifact)
- Raw metric output paths/hashes: Temporary smoke report `<TEMP>\hub_verify_pkt0004\c2_g2_eval.json`
- Observed anomalies: None. Unit tests $13/13$ PASS; `c2_g2` 4-sample smoke eval recorded `max_spatial_rel_l2 = 1.37e-7`, `max_phase_rel_l2 = 9.80e-8`, `polarity_flip_linf = 0.0`, `socs_neg_fraction = 0.0` vs. `sparse_neg_fraction = 0.3024`, `cross_mask_gm_shuffle_diag.mean_abs_diff = 1.37e-5`; `pack_metalset_pilot.py --dry-run` verified $1{,}400$ unique-family samples ($5{,}600$ PNGs, $589{,}125{,}913$ bytes, $2048 \times 2048$, `cross_split_family_overlap == 0`).
- Immediate containment action: None required.
- Notes (observation only): Gate 0 plumbing & invariants confirmed; formal Phase C training runs (`RUN-EXP-0004-001+`) will be appended chronologically below upon Tier 2 Colab Pro `L4 GPU` execution.

## RUN-EXP-0004-001 (Gate 1 `litho` $128 \times 128$ — `b0` Static SOCS Baseline)

- Start timestamp: `2026-12-17T10:57:04Z`
- End timestamp: `2026-12-17T11:46:19Z` (`48.78 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, supervised by Antigravity Hub under project-lead approval `2026-12-16`)
- Purpose: Gate 1 primary `litho` ($128 \times 128$) training & held-out test evaluation of mask-independent static `SOCS-FFT` baseline `b0` (`StaticSOCSBaseline`, $19{,}128$ params)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true` solely due to untracked `src/fd_gnn.egg-info/` from `pip install -q -e .`)
- Configuration path/hash: `configs/exp0004_pilot_128.yaml` (`69428b8e59b4435dca9c4b0adf20fe0471533ec542af0b0780b7353cbd36f9cf`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0` (`pyproject.toml`, `requirements.txt`)
- `DATA-ID` and manifest/hash: `DATA-0001` staged via verified `metalset_pilot_1400.tar` (`payload_sha256: ef18dc21a54f17583ddfc6072fd5fabd3a15f27653719fc8aa1d4567ccf9110f`); `pilot_train.csv` (`bcb60efc...`), `pilot_val.csv` (`21794480...`), `pilot_test.csv` (`c848820d...`)
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: `python -m fd_gnn.train --config configs/exp0004_pilot_128.yaml --data-root /content/MetalSet --model b0 --output-dir /content/drive/MyDrive/litho_exp0004/outputs/pilot_128 --amp` followed by `python -m fd_gnn.evaluate --config configs/exp0004_pilot_128.yaml --data-root /content/MetalSet --model b0 --checkpoint .../b0_best.pt --split test --w3-sparse-diagnostic --out-json .../b0_test_eval.json`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: Minor wall-clock note: Tier 2 Colab L4 wall time was $48.78\,\mathrm{min}$ (due to on-the-fly CPU resizing of $2048 \times 2048$ PNGs), whereas the $45\,\mathrm{min}$ cap in Plan §6.1 applies to Tier 1 local RTX 4060.
- Reason for each deviation: Tier 2 Colab Pro executed all $50$ preregistered epochs without OOM or instability.
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/pilot_128/b0_best.pt` (`sha256: 1819db5356ca2ba5baf5be1f48d973f264d95bb94b3309ce3c9188061ebc7f80`, gitignored)
- Raw metric output paths/hashes: Drive `b0_train_metrics.json` (`sha256: f24d4faa686a126755b3365ab3adac30948088ec3c8bb1343f5d63189b0f801f`), `b0_test_eval.json` (`sha256: 410cfb69d924a65b5a795be7049dc2520127b31ba57ffd23226421c5ad3e3398`)
- Observed anomalies: None (`50/50` epochs, `best_epoch: 50`, `early_stopped: false`).
- Immediate containment action: None required.
- Notes (observation only): Test `MSE` $6.8500 \times 10^{-7}$, `NMSE` $0.0154\% \pm 0.0039\%$ (median $0.0144\%$), shifted `(5, -7)` `NMSE` $0.0154\%$, `SSIM` $0.99747$, `contour_iou` $0.9930$, `spectral_rel_l2` $0.01232$, `max_spatial_rel_l2` $1.14 \times 10^{-7}$, `max_phase_rel_l2` $8.34 \times 10^{-8}$, `socs_neg_fraction` $0.0$ vs. `sparse_neg_fraction` $30.57\%$ (`min` $-0.0406$), train peak VRAM $225.1\,\mathrm{MiB}$, eval latency $0.50\,\mathrm{ms/img}$.

## RUN-EXP-0004-002 (Gate 1 `litho` $128 \times 128$ — `b2` Naive Symmetry-Breaking Baseline)

- Start timestamp: `2026-12-17T11:46:20Z`
- End timestamp: `2026-12-17T12:35:23Z` (`48.62 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, supervised by Antigravity Hub)
- Purpose: Gate 1 primary `litho` ($128 \times 128$) training & evaluation of controlled `W1`/`W2` ablation baseline `b2` (`NaiveAttnMaxFDGNN`, $232{,}424$ params)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true`, `egg-info` only)
- Configuration path/hash: `configs/exp0004_pilot_128.yaml` (`69428b8e59b4435dca9c4b0adf20fe0471533ec542af0b0780b7353cbd36f9cf`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`
- `DATA-ID` and manifest/hash: Same frozen `DATA-0001` pilot manifests as `RUN-EXP-0004-001`
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: Identical `fd_gnn.train --amp` + `fd_gnn.evaluate --split test --w3-sparse-diagnostic` with `--model b2`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: None beyond Tier 2 wall time note in `RUN-EXP-0004-001`.
- Reason for each deviation: N/A
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/pilot_128/b2_best.pt` (`sha256: 74423fa42cd0d0a12ca316fe541843d4c32c46ff866a66949d0a287cc24c89ed`)
- Raw metric output paths/hashes: Drive `b2_train_metrics.json` (`sha256: da0bbdce6e35a11da0f55794c10c5d3ffc087be59083feec7c8e4fb3d5766c63`), `b2_test_eval.json` (`sha256: c90ee04e6160b7690fc883490dcc3c77036e76c923d50cebdc398331c77f95f6`)
- Observed anomalies: None (`50/50` epochs, `best_epoch: 50`, `early_stopped: false`).
- Immediate containment action: None required.
- Notes (observation only): Test `MSE` $4.6157 \times 10^{-7}$, `NMSE` $0.0103\% \pm 0.0026\%$ (median $0.0098\%$), shifted `(5, -7)` `NMSE` $0.0119\% \pm 0.0053\%$ ($+15.6\%$ degradation), `SSIM` $0.99897$, `contour_iou` $0.9933$, `spectral_rel_l2` $0.01009$, `max_spatial_rel_l2` $5.99 \times 10^{-3}$, `max_phase_rel_l2` $1.02 \times 10^{-1}$, `polarity_flip_rel_l2` $4.13\%$, `socs_neg_fraction` $0.0$ vs. `sparse_neg_fraction` $31.12\%$ (`min` $-0.0408$), train peak VRAM $1{,}292.8\,\mathrm{MiB}$, eval latency $2.37\,\mathrm{ms/img}$.

## RUN-EXP-0004-003 (Gate 1 `litho` $128 \times 128$ — `c2_l0` `Alt 1` Local-Only Variant)

- Start timestamp: `2026-12-17T12:35:24Z`
- End timestamp: `2026-12-17T13:24:40Z` (`48.81 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, supervised by Antigravity Hub)
- Purpose: Gate 1 primary `litho` ($128 \times 128$) training & evaluation of local-only `METHOD-0003` variant `c2_l0` (`FDGNNModel`, `global_context="none"`, $273{,}432$ params)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true`, `egg-info` only)
- Configuration path/hash: `configs/exp0004_pilot_128.yaml` (`69428b8e59b4435dca9c4b0adf20fe0471533ec542af0b0780b7353cbd36f9cf`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`
- `DATA-ID` and manifest/hash: Same frozen `DATA-0001` pilot manifests as `RUN-EXP-0004-001`
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: Identical `fd_gnn.train --amp` + `fd_gnn.evaluate --split test --w3-sparse-diagnostic` with `--model c2_l0`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: None.
- Reason for each deviation: N/A
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/pilot_128/c2_l0_best.pt` (`sha256: db932b05e772e2881dd41402499e2363318b2609ad0bbc2816b62e98fb416fe6`)
- Raw metric output paths/hashes: Drive `c2_l0_train_metrics.json` (`sha256: 7da28b7e31923e407810175e258cbd50b4cb54ded5098f4ad6d686564fabda71`), `c2_l0_test_eval.json` (`sha256: 4f1c9f340b44d8e1f8571ef5c01244769d73ec3fd1123f5d854772d31302b590`)
- Observed anomalies: None (`50/50` epochs, `best_epoch: 50`, `early_stopped: false`).
- Immediate containment action: None required.
- Notes (observation only): Test `MSE` $7.4210 \times 10^{-7}$, `NMSE` $0.0168\% \pm 0.0057\%$ (median $0.0154\%$), shifted `(5, -7)` `NMSE` $0.0168\%$, `SSIM` $0.99879$, `contour_iou` $0.9893$, `spectral_rel_l2` $0.01280$, `max_spatial_rel_l2` $1.31 \times 10^{-7}$, `max_phase_rel_l2` $1.16 \times 10^{-7}$, `polarity_flip_rel_l2` $9.61 \times 10^{-8}$, `socs_neg_fraction` $0.0$ vs. `sparse_neg_fraction` $31.14\%$ (`min` $-0.0410$), train peak VRAM $2{,}068.0\,\mathrm{MiB}$, eval latency $3.74\,\mathrm{ms/img}$.

## RUN-EXP-0004-004 (Gate 1 `litho` $128 \times 128$ — `c2_g2` Primary `METHOD-0003` Candidate)

- Start timestamp: `2026-12-17T13:24:41Z`
- End timestamp: `2026-12-17T14:13:56Z` (`48.81 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, supervised by Antigravity Hub)
- Purpose: Gate 1 primary `litho` ($128 \times 128$) training & evaluation of primary `METHOD-0003` candidate `c2_g2` (`Alt 1` + Shift-Invariant `G2` Encoder $\beta$ + `Alt 4` `SOCS-FFT`, $347{,}544$ params)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true`, `egg-info` only)
- Configuration path/hash: `configs/exp0004_pilot_128.yaml` (`69428b8e59b4435dca9c4b0adf20fe0471533ec542af0b0780b7353cbd36f9cf`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`
- `DATA-ID` and manifest/hash: Same frozen `DATA-0001` pilot manifests as `RUN-EXP-0004-001`
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: Identical `fd_gnn.train --amp` + `fd_gnn.evaluate --split test --w3-sparse-diagnostic` with `--model c2_g2`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: None.
- Reason for each deviation: N/A
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/pilot_128/c2_g2_best.pt` (`sha256: e7aa51dfd3a81fa891e5ef9e73c1f60bb24e3ddf4bbccbb0010bb4a7117622c3`)
- Raw metric output paths/hashes: Drive `c2_g2_train_metrics.json` (`sha256: c3951e87917d4392a4335cacf734c613da41122c46e839fbedb57111eb010780`), `c2_g2_test_eval.json` (`sha256: 1cff6074d156cbd27b866be2aeaebb2fd71d0e7c53fd796aa522dea03da096ba`)
- Observed anomalies: None (`50/50` epochs, `best_epoch: 50`, `early_stopped: false`).
- Immediate containment action: None required.
- Notes (observation only): Test `MSE` $5.7538 \times 10^{-7}$, `NMSE` $0.0129\% \pm 0.0034\%$ (median $0.0120\%$; $-16.17\%$ vs. `b0`, $-23.03\%$ vs. `c2_l0`), shifted `(5, -7)` `NMSE` $0.0129\%$, `SSIM` $0.99890$, `contour_iou` $0.9917$, `spectral_rel_l2` $0.01128$, `max_spatial_rel_l2` $1.41 \times 10^{-7}$, `max_phase_rel_l2` $1.22 \times 10^{-7}$, `polarity_flip_rel_l2` $1.01 \times 10^{-7}$, `cross_mask_gm_shuffle_diag.mean_abs_diff` $7.32 \times 10^{-6}$ (`max` $4.25 \times 10^{-4}$), `socs_neg_fraction` $0.0$ vs. `sparse_neg_fraction` $31.12\%$ (`min` $-0.0409$), train peak VRAM $2{,}083.0\,\mathrm{MiB}$, eval latency $3.77\,\mathrm{ms/img}$.

## RUN-EXP-0004-005 (Gate 1 `litho` $128 \times 128$ — `direct_cnn` Parameter-Matched Spatial Baseline)

- Start timestamp: `2026-12-17T14:13:57Z`
- End timestamp: `2026-12-17T15:02:56Z` (`48.56 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, supervised by Antigravity Hub)
- Purpose: Gate 1 primary `litho` ($128 \times 128$) training & evaluation of parameter-matched spatial baseline `direct_cnn` (`DirectCNNBaseline`, $362{,}321$ params)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true`, `egg-info` only)
- Configuration path/hash: `configs/exp0004_pilot_128.yaml` (`69428b8e59b4435dca9c4b0adf20fe0471533ec542af0b0780b7353cbd36f9cf`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`
- `DATA-ID` and manifest/hash: Same frozen `DATA-0001` pilot manifests as `RUN-EXP-0004-001`
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: Identical `fd_gnn.train --amp` + `fd_gnn.evaluate --split test --w3-sparse-diagnostic` with `--model direct_cnn`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: None.
- Reason for each deviation: N/A
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/pilot_128/direct_cnn_best.pt` (`sha256: 6c349b82eb4d949528e7081622f8dc31c2b34db3b97416f7985f7b79fa0d0569`)
- Raw metric output paths/hashes: Drive `direct_cnn_train_metrics.json` (`sha256: 94f8482239865a3831c9e902be7e0c1ab84707b09eed01438ba9ccf6635711b7`), `direct_cnn_test_eval.json` (`sha256: 00583af57e31294da7b117fa747e2a5b7f5277a6973e7a3152b9b5295d838cae`)
- Observed anomalies: None (`50/50` epochs, `best_epoch: 50`, `early_stopped: false`).
- Immediate containment action: None required.
- Notes (observation only): Test `MSE` $1.0911 \times 10^{-5}$, `NMSE` $0.2321\% \pm 0.0384\%$ (median $0.2285\%$), shifted `(5, -7)` `NMSE` $0.2352\%$, `SSIM` $0.99334$, `contour_iou` $0.9488$, `spectral_rel_l2` $0.04803$, `max_spatial_rel_l2` $1.38 \times 10^{-2}$, `polarity_flip_rel_l2` $125.8\%$, train peak VRAM $557.1\,\mathrm{MiB}$, eval latency $1.07\,\mathrm{ms/img}$. Gate 2 (`resist` `W5` probe, `RUN-EXP-0004-006+`) launched immediately at `15:07Z` on the same connected Colab L4 runtime.

## RUN-EXP-0004-006 (Gate 2 `resist` $128 \times 128$ — `b0` Pure `SOCS-FFT`)

- Start timestamp: `2026-12-17T15:07:01Z`
- End timestamp: `2026-12-17T15:43:39Z` (`36.21 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, Cell 6, supervised by Antigravity Hub)
- Purpose: Gate 2 conditional `W5` `resist` nonlinearity probe ($128 \times 128$) — mask-independent `b0` (`StaticSOCSBaseline`, $19{,}128$ params) under pure `SOCS-FFT` (`--no-resist-sigmoid-head`)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true`, `egg-info` only)
- Configuration path/hash: `configs/exp0004_w5_resist_probe.yaml` (`aae556f2cf3294f218353636d9979b6bc06fec65d0821a9a83d2329fdfc15fea`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`
- `DATA-ID` and manifest/hash: Same frozen `DATA-0001` pilot manifests (`target_channel: resist`)
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: `python -m fd_gnn.train --config configs/exp0004_w5_resist_probe.yaml --data-root /content/MetalSet --model b0 --no-resist-sigmoid-head --output-dir .../w5_resist_pure --amp` + matching `fd_gnn.evaluate --split test --w3-sparse-diagnostic`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: None (preregistered early stopping triggered cleanly at epoch $38 = \text{best epoch } 23 + \text{patience } 15$).
- Reason for each deviation: N/A
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/w5_resist_pure/b0_best.pt` (`sha256: 9ce84b74b42f5ac6243ebf8f6dc42e98d4dfa0e585e909f1ff7a899047dda670`)
- Raw metric output paths/hashes: Drive `w5_resist_pure/b0_train_metrics.json` (`sha256: 6516a41c0b96d0d753b5bbed377294e9b193c7490b8feaa4db226a77`), `w5_resist_pure/b0_test_eval.json` (`sha256: d510d31890c7eea9148a99c4d26c81cfc3b3f6b17f58116d18e1fbca71b7e651`)
- Observed anomalies: None (`38/50` epochs, `best_epoch: 23`, `early_stopped: true`).
- Immediate containment action: None required.
- Notes (observation only): Test `MSE` $4.4215 \times 10^{-3}$, `NMSE` $25.2237\% \pm 8.8552\%$ (median $23.3372\%$), shifted `(5, -7)` `NMSE` $25.2237\%$, `SSIM` $0.42793$, `contour_iou` $0.7280$, `sobel_grad_l1` $0.11282$, `contour_mae` $0.00755$, `spectral_rel_l2` $0.49652$, `max_spatial_rel_l2` $1.33 \times 10^{-7}$, `max_phase_rel_l2` $7.65 \times 10^{-8}$, `socs_neg_fraction` $0.0$ vs. `sparse_neg_fraction` $22.61\%$ (`min` $-0.0746$), train peak VRAM $225.1\,\mathrm{MiB}$, eval latency $0.50\,\mathrm{ms/img}$.

## RUN-EXP-0004-007 (Gate 2 `resist` $128 \times 128$ — `b0` with Scalar Sigmoid Calibration)

- Start timestamp: `2026-12-17T15:43:40Z`
- End timestamp: `2026-12-17T16:31:54Z` (`47.84 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, Cell 6, supervised by Antigravity Hub)
- Purpose: Gate 2 conditional `W5` `resist` nonlinearity probe ($128 \times 128$) — `b0` ($19{,}130$ params) with pointwise shift-equivariant scalar sigmoid head $\sigma(a\,I(x)+c)$ (`--resist-sigmoid-head`)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true`, `egg-info` only)
- Configuration path/hash: `configs/exp0004_w5_resist_probe.yaml` (`aae556f2cf3294f218353636d9979b6bc06fec65d0821a9a83d2329fdfc15fea`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`
- `DATA-ID` and manifest/hash: Same frozen `DATA-0001` pilot manifests (`target_channel: resist`)
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: `fd_gnn.train --resist-sigmoid-head` + `fd_gnn.evaluate --resist-sigmoid-head --split test --w3-sparse-diagnostic` with `--model b0`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: None.
- Reason for each deviation: N/A
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/w5_resist_sigmoid/b0_best.pt` (`sha256: 12f9e5c85038003cde7a3324799d2658380e07edb96992ddfe9398b7808b3106`)
- Raw metric output paths/hashes: Drive `w5_resist_sigmoid/b0_train_metrics.json` (`sha256: 891a7ac207f1660bc97dff459759f2d6c3c7d440749cfc4248e9be8ac64cc475`), `w5_resist_sigmoid/b0_test_eval.json` (`sha256: 2393379f4ae8fb541b7878b6efad99b1dc1de169672f1a27ce303f38efee5d4d`)
- Observed anomalies: Background minimum output remained elevated at `min_intensity = 0.05452` (`radial_eq[0] = 0.05990`) after $50$ epochs under `lr=1e-3`, raising global `NMSE`/`SSIM` error despite improved `contour_iou` ($0.7985$) and `sobel_grad_l1` ($0.07582$).
- Immediate containment action: Recorded as empirical observation without modifying preregistered config/code; analyzed as post-hoc diagnostic in `Result.md`.
- Notes (observation only): Test `MSE` $6.1268 \times 10^{-3}$, `NMSE` $38.5758\% \pm 20.8563\%$ (median $32.4848\%$), shifted `(5, -7)` `NMSE` $38.5758\%$, `SSIM` $0.09269$, `contour_iou` $0.7985$, `sobel_grad_l1` $0.07582$, `contour_mae` $0.00563$, `spectral_rel_l2` $0.60531$, `max_spatial_rel_l2` $1.19 \times 10^{-7}$, `max_phase_rel_l2` $7.59 \times 10^{-8}$, `sparse_neg_fraction` $25.54\%$, train peak VRAM $222.1\,\mathrm{MiB}$, eval latency $0.50\,\mathrm{ms/img}$.

## RUN-EXP-0004-008 (Gate 2 `resist` $128 \times 128$ — `c2_g2` Pure `SOCS-FFT`)

- Start timestamp: `2026-12-17T16:31:55Z`
- End timestamp: `2026-12-17T17:20:18Z` (`47.94 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, Cell 6, supervised by Antigravity Hub)
- Purpose: Gate 2 conditional `W5` `resist` nonlinearity probe ($128 \times 128$) — primary `METHOD-0003` candidate `c2_g2` ($347{,}544$ params) under pure `SOCS-FFT` (`--no-resist-sigmoid-head`)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true`, `egg-info` only)
- Configuration path/hash: `configs/exp0004_w5_resist_probe.yaml` (`aae556f2cf3294f218353636d9979b6bc06fec65d0821a9a83d2329fdfc15fea`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`
- `DATA-ID` and manifest/hash: Same frozen `DATA-0001` pilot manifests (`target_channel: resist`)
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: `fd_gnn.train --no-resist-sigmoid-head` + `fd_gnn.evaluate --no-resist-sigmoid-head --split test --w3-sparse-diagnostic` with `--model c2_g2`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: None.
- Reason for each deviation: N/A
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/w5_resist_pure/c2_g2_best.pt` (`sha256: 961dd7046054a8f9af07f0f839ec928c307317663bc0a26b61740320dd24c3ad`)
- Raw metric output paths/hashes: Drive `w5_resist_pure/c2_g2_train_metrics.json` (`sha256: c59e3404d7d3d02fac338cbefd36ab3ef283ed5a45a547e2f18bd66d358a7abb`), `w5_resist_pure/c2_g2_test_eval.json` (`sha256: a53544f398a6b0da7300b4245d86afc8bba1e611128bfad32755a13d0aab032c`)
- Observed anomalies: None (`50/50` epochs, `best_epoch: 49`, `early_stopped: false`).
- Immediate containment action: None required.
- Notes (observation only): Test `MSE` $1.2267 \times 10^{-3}$, `NMSE` $6.5560\% \pm 1.3634\%$ (median $6.5242\%$; $-74.01\%$ relative reduction vs. `w5_resist_pure/b0`), shifted `(5, -7)` `NMSE` $6.5560\%$, `SSIM` $0.79916$, `contour_iou` $0.8632$, `sobel_grad_l1` $0.06081$, `contour_mae` $0.00335$, `spectral_rel_l2` $0.25469$, `max_spatial_rel_l2` $2.26 \times 10^{-7}$, `max_phase_rel_l2` $1.58 \times 10^{-7}$, `cross_mask_gm_shuffle_diag.mean_abs_diff` $4.97 \times 10^{-6}$, `socs_neg_fraction` $0.0$ vs. `sparse_neg_fraction` $36.98\%$ (`min` $-0.1029$, `socs_vs_sparse_nmse` $73.89\%$), train peak VRAM $2{,}083.0\,\mathrm{MiB}$, eval latency $3.77\,\mathrm{ms/img}$.

## RUN-EXP-0004-009 (Gate 2 `resist` $128 \times 128$ — `c2_g2` with Scalar Sigmoid Calibration)

- Start timestamp: `2026-12-17T17:20:19Z`
- End timestamp: `2026-12-17T18:08:50Z` (`48.06 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, Cell 6, supervised by Antigravity Hub)
- Purpose: Gate 2 conditional `W5` `resist` nonlinearity probe ($128 \times 128$) — `c2_g2` ($347{,}546$ params) with pointwise shift-equivariant scalar sigmoid head (`--resist-sigmoid-head`)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true`, `egg-info` only)
- Configuration path/hash: `configs/exp0004_w5_resist_probe.yaml` (`aae556f2cf3294f218353636d9979b6bc06fec65d0821a9a83d2329fdfc15fea`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`
- `DATA-ID` and manifest/hash: Same frozen `DATA-0001` pilot manifests (`target_channel: resist`)
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: `fd_gnn.train --resist-sigmoid-head` + `fd_gnn.evaluate --resist-sigmoid-head --split test --w3-sparse-diagnostic` with `--model c2_g2`
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: None.
- Reason for each deviation: N/A
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/w5_resist_sigmoid/c2_g2_best.pt` (`sha256: 543527c49ba8df73b82cbbb5ef25ccc2e6b2cc4cf8ba5cd06e6b76eda1f8e07b`)
- Raw metric output paths/hashes: Drive `w5_resist_sigmoid/c2_g2_train_metrics.json` (`sha256: 96eb8b02896b7990f5207779e3f1c4407aae318002b0bcee704d6fa847d16e73`), `w5_resist_sigmoid/c2_g2_test_eval.json` (`sha256: f4646a51af39394f1f2fc64609e25264c99093dcfaafd3994ab1e59b920f2a4c`)
- Observed anomalies: Same scalar-sigmoid background bias floor as `RUN-EXP-0004-007` (`min_intensity = 0.05474`, `radial_eq[0] = 0.05379`), yielding elevated global `NMSE` ($22.1315\%$, still $-42.63\%$ vs. `w5_resist_sigmoid/b0`) alongside sharp contour recovery (`contour_iou = 0.9059`, `sobel_grad_l1 = 0.03027`, `contour_mae = 0.00236`).
- Immediate containment action: Recorded honestly; analyzed as post-hoc diagnostic in `Result.md`.
- Notes (observation only): Test `MSE` $3.3552 \times 10^{-3}$, `NMSE` $22.1315\% \pm 13.8130\%$ (median $18.5309\%$), shifted `(5, -7)` `NMSE` $22.1315\%$, `SSIM` $0.11572$, `contour_iou` $0.9059$, `sobel_grad_l1` $0.03027$, `contour_mae` $0.00236$, `spectral_rel_l2` $0.45430$, `max_spatial_rel_l2` $6.58 \times 10^{-7}$, `max_phase_rel_l2` $1.73 \times 10^{-7}$, `cross_mask_gm_shuffle_diag.mean_abs_diff` $6.11 \times 10^{-4}$ (`max` $0.1203$), `socs_neg_fraction` $0.0$ vs. `sparse_neg_fraction` $39.11\%$ (`min` $-0.1599$, `socs_vs_sparse_nmse` $77.19\%$), train peak VRAM $2{,}080.9\,\mathrm{MiB}$, eval latency $3.77\,\mathrm{ms/img}$.

## RUN-EXP-0004-010 (Gate 2 `resist` $128 \times 128$ — `direct_cnn` Spatial Baseline)

- Start timestamp: `2026-12-17T18:08:51Z`
- End timestamp: `2026-12-17T18:57:07Z` (`47.85 min` train)
- Operator: Tier 2 Google Colab Pro (`notebooks/exp0004_colab_runner.ipynb`, Cell 6, supervised by Antigravity Hub)
- Purpose: Gate 2 conditional `W5` `resist` nonlinearity probe ($128 \times 128$) — parameter-matched spatial baseline `direct_cnn` (`DirectCNNBaseline`, $362{,}321$ params, native spatial output activation)
- Plan version/frozen hash: `06_Experiments/EXP-0004/Plan.md` (`aa4d383287ab801686e83fcc3bcd546725be5119687fff38ee90737258723528`)
- Code revision: `ec8cbab367b56ecdf7d98f0ec73ace88a36e6173` (`git_dirty: true`, `egg-info` only)
- Configuration path/hash: `configs/exp0004_w5_resist_probe.yaml` (`aae556f2cf3294f218353636d9979b6bc06fec65d0821a9a83d2329fdfc15fea`)
- Environment/lockfile hash: `Python 3.13.18`, `torch 2.14.1+cu130`, `CUDA 13.0`
- `DATA-ID` and manifest/hash: Same frozen `DATA-0001` pilot manifests (`target_channel: resist`)
- Hardware: Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM)
- Exact command/runner: `fd_gnn.train` + `fd_gnn.evaluate --split test --w3-sparse-diagnostic` with `--model direct_cnn` (output dir `w5_resist_direct`)
- Random seed(s): `42`
- Status: `completed`
- Exit code/error: `0`
- Deviations from Plan: None (`DirectCNN` uses its native output head once rather than duplicating identical pure/sigmoid `SOCS-FFT` head toggles).
- Reason for each deviation: `DirectCNN` does not use a `SOCS-FFT` renderer.
- Output artifact paths/hashes: Drive `MyDrive/litho_exp0004/outputs/w5_resist_direct/direct_cnn_best.pt` (`sha256: 6a662ff34b460cfdfa7be00d13de9c0337c4a267124a3c42bdefe02981628c00`)
- Raw metric output paths/hashes: Drive `w5_resist_direct/direct_cnn_train_metrics.json` (`sha256: d521c9699f7e08cfce20dae19b3f7b747b5ea4f62545f724236a1d5865279be0`), `w5_resist_direct/direct_cnn_test_eval.json` (`sha256: 88e7e6097410edf3361196cf5cc95c2b7c2bebc0d8dfcb0e19b78c018c906a1f`), aggregate summary `MyDrive/litho_exp0004/outputs/exp0004_colab_summary.json` (`sha256: 0ded8103b386d64041415019588d7bed54701bc34035a139a73844e92082c470`, generated by Cell 7 at `18:57:39Z`).
- Observed anomalies: None (`50/50` epochs, `best_epoch: 50`, `early_stopped: false`).
- Immediate containment action: None required.
- Notes (observation only): Test `MSE` $9.8324 \times 10^{-5}$, `NMSE` $0.4636\% \pm 0.1883\%$ (median $0.4343\%$), shifted `(5, -7)` `NMSE` $0.5058\%$ ($+9.10\%$ degradation), `SSIM` $0.99145$, `contour_iou` $0.9488$, `sobel_grad_l1` $0.01014$, `contour_mae` $0.00136$, `spectral_rel_l2` $0.06672$, `max_spatial_rel_l2` $3.95 \times 10^{-2}$, `polarity_flip_rel_l2` $99.99\%$, train peak VRAM $556.9\,\mathrm{MiB}$, eval latency $1.07\,\mathrm{ms/img}$. All $10$ preregistered Gate 1 and Gate 2 runs completed cleanly.

## Correction entries

Use this form without editing the original entry:

*(None yet.)*

## Log checklist

- [x] Failed and stopped runs are preserved.
- [x] Every run has a permanent Run ID.
- [x] Commands, revisions, configs, data, environment, and seeds are resolvable.
- [x] Deviations and anomalies are explicit.
- [x] Artifact hashes are recorded.
- [x] Interpretations are deferred to `Result.md`.
