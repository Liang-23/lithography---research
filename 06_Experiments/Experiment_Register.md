---
schema_version: "1.0"
id: EXPERIMENT-REGISTER
type: register
lifecycle_status: active
authority_class: working
authority_scope: experiment-index-only
created_by: ai
content_origin: ai-assisted
created_at: 2026-08-26
updated_at: 2026-12-22
review_status: unreviewed
core_alignment: pass
exclude_from_synthesis: false
---

# Experiment Register

| EXP-ID | Title | Experiment state | HYP-ID | METHOD-ID | PC-ID | DATA-ID | Plan frozen | Result | Owner | Updated |
|---|---|---|---|---|---|---|---|---|---|---|
| EXP-0001 | [Data-only baseline versus SSIM-loss ablation](EXP-0001/Plan.md) | draft (blocked) | — | — | Not assumed applicable | — | No | Not created | project-lead | 2026-08-27 |
| EXP-0002 | [Architecture 3 kernel-prediction optical-renderer feasibility prototype](EXP-0002/Plan.md) | draft (blocked) | HYP-0001, HYP-0002 | METHOD-0001 | — | DATA-0001 | No | Not created | project-lead | 2026-09-21 |
| EXP-0003 | [FD-NIG synthetic frequency-difference aggregation feasibility](EXP-0003/Plan.md) | draft (blocked) | — (method-local linkage approved 2026-10-11; no HYP-0004) | METHOD-0002 | — | — (synthetic only) | No | Not created | project-lead | 2026-10-11 |
| EXP-0004 | [METHOD-0003 FD-GNN (Alt 1 + Alt 4 SOCS-FFT + G2) real-data feasibility and W1–W6 validation](EXP-0004/Plan.md) | completed | — (method-local real-data feasibility & W1–W6 validation approved 2026-12-16; no HYP-0004) | METHOD-0003 | — | DATA-0001 | Yes (2026-12-16) | [Result](EXP-0004/Result.md) | project-lead | 2026-12-17 |
| EXP-0005 | Resist readout and full-spectrum conditioning ablations on NVIDIA L4 (`EXP-0005/Plan.md`) | completed (single-seed $128\times128$, not verified) | — (method-local ablation approved 2026-12-18) | METHOD-0003 | — | DATA-0001 (frozen EXP-0004 pilot splits only, EV-0007 unverified) | Yes (2026-12-18) | `EXP-0005/Run_Log.md` and `EXP-0005/Result.md` | project-lead | 2026-12-18 |
| EXP-0006 | [METHOD-0003 两阶段显影读出与全局调制消融](EXP-0006/Plan.md) | completed (Stage 1 + Stage 2 3-seed $128\times128$, not verified) | — (method-local ablation approved 2026-12-21) | METHOD-0003 | 无新增物理修正 | DATA-0001，冻结 pilot | Yes (2026-12-21) | [Run_Log](EXP-0006/Run_Log.md) and [Result](EXP-0006/Result.md) | project-lead | 2026-12-22 |
