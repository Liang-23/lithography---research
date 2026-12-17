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
updated_at: 2026-12-16
owner: project-lead
review_status: unreviewed
core_alignment: pass
experiment_id: EXP-0004
experiment_state: preregistered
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
