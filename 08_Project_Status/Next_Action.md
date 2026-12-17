---
schema_version: "1.0"
id: NEXT-ACTION
type: action-register
lifecycle_status: active
authority_class: working
authority_scope: planning-only
created_by: ai
content_origin: ai-assisted
creation_authorization: "User request on 2026-08-26"
review_status: pending-user-review
reviewed_by:
approved_by:
approval_ref:
created_at: 2026-08-26
updated_at: 2026-12-17
core_alignment: pass
exclude_from_synthesis: true
---

# Next Action

This file contains bounded actions, not an open-ended idea list. An action may be `proposed`, `approved`, `in-progress`, `completed`, `blocked`, or `cancelled`.

## Current next step

`NA-0014` is the active **proposed** next step: review `06_Experiments/EXP-0004/Result.md` with the advisor and decide the next experimental milestone (e.g., dataset RAM caching + 3-seed confirmation / $256 \times 256$ scale-up, designing a properly initialized shift-equivariant nonlinear resist readout stage atop `FD-GNN` aerial intensity to close the `resist` gap vs. `DirectCNN`, and/or acquiring physics-rich `M3D` / variable-$\alpha$ data). `NA-0013` is **completed** (`EXP-0004` Gate 0/1/2 all $10$ formal pilot runs finished on Tier 2 Colab Pro `L4 GPU`; `METHOD-0003` updated to `tested` candidate/draft). `NA-0010` remains blocked for separate Architecture 3. No Method is selected, no ADR created, and no Core file modified.

## NA-0001 — Review governance skeleton

- **Status:** cancelled
- **Owner:** project lead
- **Purpose:** Review the new `AGENTS.md`, `Core_Governance.md`, routing, status, registers, templates, Relationship Schema, and proposed `ADR-0001`.
- **Cancellation reason:** The user explicitly rejected the custom Relationship Schema/Graph architecture on 2026-08-26. `ADR-0001` was rejected before acceptance, so this mixed review action is no longer valid.
- **Replacement:** `NA-0005` covers review of the remaining governance and corrected Wiki synchronization system.
- **Core impact:** None unless the user requests a Core governance revision.

## NA-0002 — Admit the first Background sources

- **Status:** completed
- **Owner:** project lead and AI Agent under explicit paper-level approval
- **Purpose:** Select only project-relevant original sources, place them in `raw/` or explicitly register them, and assign `SRC-ID`s.
- **Completion condition:** Source provenance, version, path, hash, allowed use, and review status are recorded.
- **Completion confirmation:** The project lead approved eleven exact artifacts; lawful acquisition, integrity/version verification, and formal admission were completed as `SRC-0003` through `SRC-0013` by 2026-08-30. All eleven subsequently reached `tier2_review_status: agent-complete`; this does not constitute Human Audit or claim-level Evidence verification.
- **Core impact:** None. Source admission and Tier 2 ingestion do not select a Physics Constraint, Hypothesis, Method, Experiment, simulator, dataset, or scientific default.

## NA-0003 — Establish the first Physics Constraint candidate

- **Status:** blocked
- **Blocked by:** relevant verified Evidence and Data/Simulator definitions
- **Purpose:** Create one complete `PC-####` record for a computable terminal-output physical constraint.
- **Completion condition:** Equation/operator, variables, units, validity regime, projection definition, inference compatibility, failure modes, evidence, and rejection experiment are specified.

## NA-0004 — Preregister the first decisive experiment

- **Status:** blocked
- **Blocked by:** accepted Data/Simulator contract, ready-to-test Physics Constraint, Hypothesis, and Method Design
- **Purpose:** Compare a controlled data-only baseline with the selected physical-integration mechanism under frozen data, backbone, compute, metrics, and thresholds.
- **Completion condition:** `EXP-####/Plan.md` is complete and approved before any formal run.

## NA-0005 — Review corrected governance and Wiki synchronization

- **Status:** completed
- **Owner:** project lead
- **Purpose:** Review the governance skeleton that remains pending and the active Governance-to-Wiki synchronization rules. The Obsidian-native architecture itself was explicitly accepted in `ADR-0002`.
- **Completion condition:** User confirms the remaining governance text or requests bounded revisions.
- **Completion confirmation:** The user confirmed completion and accepted the current governance structure on 2026-08-27.
- **Outcome:** Governance ownership, task-specific routing, detailed Wiki workflow ownership, derived-only Wiki authority, the strategic-versus-experiment-local decision boundary, and candidate-Method experimental progression were reviewed and accepted. The source-admission, experiment-local planning, and strategic ADR approval-checkpoint simulations passed their governance boundaries.
- **Core impact:** None. This completion is administrative and does not change the research direction, scientific content, project Method, simulator, dataset, Experiment, Evidence, or persistent scientific default.

## NA-0006 — Retire the custom Graph projection

- **Status:** completed
- **Owner:** AI Agent under explicit user instruction
- **Purpose:** Reject `ADR-0001`, archive the empty relationship registry and standalone Graph module, activate Markdown Wiki synchronization, and validate an Obsidian-resolvable link path.
- **Completion condition:** Obsolete active paths are absent, archive history is recorded, health/lint read Markdown directly, all test links resolve, and no visual graph generation step remains.
- **Core impact:** None. Locked research files and scientific meaning remain unchanged.

## NA-0007 — Select pivotal Sources and prepare Human Audit

- **Status:** in-progress
- **Owner:** project lead / Human reviewer, with Agent preparation limited to the canonical Human Audit procedure
- **Approval reference:** User-directed Project Status reconciliation on 2026-08-31.
- **Purpose:** Select the pivotal subset from `SRC-0003` through `SRC-0013`, record the selection and audit order, and prepare the canonical Human Audit inputs without promoting Tier 2 content into verified Evidence.
- **Why this precedes Human Audit:** `Q-0001` records pivotal-paper selection as not started and defines it as the step immediately preceding the required Human Audit. Human Audit execution therefore remains gated until this selection is recorded.
- **Completion condition:** The pivotal Source set and audit order are recorded through the canonical campaign/Source route, after which Human Audit may begin under its required procedure.
- **Progress:** The project lead selected `SRC-0003`; targeted P1-P4 Human Audit completed on 2026-09-01, with corrected P1 wording and verified `EV-0001` through `EV-0003`. The project lead subsequently selected `SRC-0004`, completed its targeted P1-P4 Human Audit, and explicitly approved `EV-0004` through `EV-0006`; all three are verified and semantically projected into the existing PADM Wiki representation. The remaining pivotal subset and audit order are not yet fully recorded.
- **Excluded parallel work:** No claim-level Evidence creation, citation snowballing, new literature discovery, Physics Constraint selection, Hypothesis creation, Method selection, Experiment design, field-wide novelty assessment, or Core modification.
- **Core impact:** None. `SRC-0003` and `SRC-0004` targeted P1-P4 Human Audits and `EV-0001` through `EV-0006` verification are complete; Human Audit for the remaining Sources remains `not-started`. This action does not modify Core.

## NA-0008 — PADM-focused literature synthesis and three draft hypotheses

- **Status:** completed
- **Owner:** AI Agent under project-lead instruction
- **Authorization:** Explicit request to implement the PADM-focused plan, 2026-09-13.
- **Delivered:** BG-0002; HYP-0001 (conditional diffusion), HYP-0002 (correction knowledge transfer), HYP-0003 (label efficiency); Chinese semantic Wiki synthesis; PADM preference and ΠNet reading records; updated registers and navigation.
- **Comparison boundary:** Conditional diffusion with U-Net is the preferred investigation candidate; correction-to-learning remains the physics thread; high-fidelity label reduction is the data goal. Representation freedom remains to be tested. No architecture or physical formula was selected.
- **Completion condition:** Sources, transfer assumptions, variables, comparisons, rejection/inconclusive conditions, missing inputs, and separate training/inference costs are recorded; the Wiki carries meaningful explanations with draft status.
- **Unresolved:** No first output stage, DATA/PC contract, executable Method, metric thresholds, or new Experiment. Corpus count is 13 registered Sources; the fourteenth is unconfirmed. The 15 pre-existing broken links remain reported separately.

## NA-0009 — Discuss the minimum definitions for the draft comparisons

- **Status:** proposed
- **Owner:** project lead with Agent assistance
- **Purpose:** Use BG-0002 and HYP-0001–HYP-0003 to narrow the next information request, before choosing a final architecture or running an experiment.
- **Discussion order:** First clarify the role of the user's proposed few physical parameters: whether they determine the entire image or guide correction of a full neural image, and whether the image-generation module also reads the original mask/conditions. Explain correction of complete output versus a physically defined per-step clean estimate without selecting either interface. Then identify the target physical output/reference, candidate relations and inputs, available high-fidelity/approximate resources, and quality/label-budget/deployment-cost criteria. Missing formulas do not block the conceptual discussion; they do block claiming a specified or executable Method.
- **HYP-specific outputs:** HYP-0001 needs task/conditioning/sampling-cost definitions; HYP-0002 needs a valid correction and its derivative/target boundary, with privileged information only if available; HYP-0003 needs target provenance, independent-label accounting, and sufficient physics signals.
- **Completion condition:** A bounded definition-gap list with concrete source/data requirements is reviewed; absent information is not filled with assumptions disguised as facts.
- **Limits:** No external acquisition, simulator adoption, DATA/PC promotion, model training, or experiment execution is initiated under this proposed action. Formal records and approvals follow their normal routes once concrete definitions are available.

## NA-0010 — Prepare the Architecture 3 kernel-prediction feasibility prototype

- **Status:** blocked
- **Owner:** project lead with Agent assistance
- **Date:** 2026-09-21
- **Trigger:** The user supplied a revised architecture and explicitly authorized a read-only audit of `D:\project\lithobench-main`.
- **Purpose:** Prepare the candidate method, data record, and experiment plan for a U-Net that predicts a kernel tensor `B` and an explicit differentiable FFT renderer.
- **Required order:** Freeze the matched-data contract and manifests; implement and gradient-test the FFT renderer; build a new conditioned U-Net with a one-kernel complex output head; overfit one sample and a tiny subset; compare with the direct-image baseline; only then consider multiple kernels, diffusion sampling, and the correction branch.
- **Blockers:** DATA-0001 is unfrozen; `alpha` is absent from the data; the exact `B` and multi-kernel combination contracts are open; external kernel assets are undecoded; no physical-constraint record exists for Stage 2; and no implementation is present in the current project.
- **Completion condition:** EXP-0002 is fully specified and approved, with data/tensor/simulator contracts and implementation artifacts ready before any run.
- **Evidence/report:** `08_Project_Status/Experiment_Preparation_Report_2026-09-21.md`.


## NA-0011 — Design and compare FD-GNN internal aggregation

- **Status:** completed (conceptual specification merged into METHOD-0003)
- **Owner:** project lead with AI assistance.
- **Date:** 2026-10-14 (completed 2026-12-15).
- **Purpose:** Specify $w_\theta(q)$, hidden update $U_\theta$, effective-mode readout, FFT/complex contracts, and a fair comparison of aggregation variants for the independent `METHOD-0003` concept.
- **Research framing:** $p_{k,l}=A(k)A^*(l)$ is known; final pair contribution routes only to $q=k-l$. Internal incident Pair-to-Frequency-Node hidden message passing is separate from that physical output route.
- **Completion confirmation (2026-12-15):** Architectural weakness analysis (`W1`–`W6`), the `Alt 1` Dual-Stream equivariant MPNN with bidirectional $D_q$ 4-point trispectrum contraction $\tau_{k,l}^{(t)}$, guarded PNA + smooth `soft-modulus` pooling + bias-free $W_{\mathbb{C}}$, the decoupled $2\times$ frequency zero-padded `Alt 4` `SOCS-FFT` renderer, and the `B0`/`B2`/`C2` controlled comparison ladder have been specified and merged into `05_Method_Design/METHOD-0003_Mask_Conditioned_Effective_Mode_FD_GNN.md` (`method_state: specified`, still `lifecycle_status: draft` / `candidate-method-only`), with canonical Chinese architecture diagrams archived under `docs/architecture_diagrams/`.
- **Epistemic & governance boundaries preserved:** All `NA-0011` derivations remain `content_origin: ai-assisted` theoretical analysis; `SRC-0016`–`SRC-0018` remain unaudited candidate background (zero `EV-####` promotion); no ADR was created, no Core file was modified, no Method was selected, and empirical validation is delegated to preregistered `EXP-0004` (`NA-0013`).


## NA-0012 — Specify FD-GNN full-spectrum Global Encoder candidates

- **Status:** completed (conceptual specification merged into METHOD-0003)
- **Owner:** project lead with AI assistance.
- **Date:** 2026-10-14 (completed 2026-12-15).
- **Trigger:** Project lead acknowledged three alternative Mode Generator inputs: L0 local-only, G1 pooled graph-global and G2 separate full input spectrum-global.
- **Purpose:** Compare lightweight ways to encode the complete 2D complex Fourier spectrum into a mask-specific global signal $g_M^{\mathrm{spectrum}}$, preserving normalized absolute $(k_x, k_y)$, complex phase handling, and meaningful 2D spectral structure without violating spatial shift symmetry.
- **Completion confirmation (2026-12-15):** Shift-variant Encoder $\alpha$ (raw $[\operatorname{Re}A, \operatorname{Im}A]$ real CNN/pooling) was explicitly rejected for breaking $0\Delta$ mode shift-invariance. Shift-Invariant `G2` (Encoder $\beta$, per-mask lightweight 2D spectral CNN + global `mean`/`max` readout over $X_{\mathrm{spec}}^{\mathrm{inv}}(j) = [\lvert A(j) \rvert, \log(\lvert A(j) \rvert + \epsilon), \lvert A(j) \rvert^2, \widetilde{j}_x, \widetilde{j}_y]$) and Shift-Invariant `G1` were specified and merged into `METHOD-0003`, with the controlled `L0`/`G1`/`G2` experimental comparison protocol frozen in `06_Experiments/EXP-0004/Plan.md`.
- **Epistemic & governance boundaries preserved:** Conceptual specification only (`content_origin: ai-assisted`); preserves the strict three-node topology and per-mask side-channel boundary; makes no empirical superiority claim, no Method selection, no ADR acceptance, and no Core modification.


## NA-0013 — Review and approve EXP-0004/Plan.md and launch Phase C real-dataset validation

- **Status:** completed (`2026-12-17`; all $10$ preregistered Gate 1 `litho` and Gate 2 `resist` pilot runs finished on Tier 2 Colab Pro `L4 GPU`, logged in `06_Experiments/EXP-0004/Run_Log.md` and `Result.md`)
- **Owner:** project lead (Plan review and approval), with compute execution across Tier 1–3
- **Date:** 2026-12-15
- **Trigger:** Advisor feasibility review sign-off to validate `METHOD-0003` on real `DATA-0001` (`MetalSet`) data, completion of `NA-0011` and `NA-0012` into specified `METHOD-0003`, portable relative-path family-grouped manifest freeze under `06_Experiments/EXP-0004/manifests/`, and Phase B implementation (`src/fd_gnn/`) with Gate 0 physics/symmetry unit tests (`tests/test_fd_gnn_physics.py`).
- **Purpose:** Review and explicitly approve `06_Experiments/EXP-0004/Plan.md` (including method-local linkage without creating `HYP-0004`, Gate 1 `litho` aerial validation across `B0`/`B2`/`C2-L0`/`C2-G1`/`C2-G2`/`DirectCNN` + `W3` sparse-renderer diagnostic, conditional Gate 2 `W5` `resist` nonlinearity probe under both pure `SOCS-FFT` and `SOCS-FFT` + learnable scalar shift-equivariant sigmoid calibration, and preregistered thresholds), freeze Section 8 of the Plan, and execute Phase C training/evaluation across the 3-tier compute escalation policy:
  - **Tier 1 (Local Workstation):** Windows RTX 4060 ($8\,\mathrm{GB}$ VRAM, $\le 45\,\mathrm{min}$/model or $50$ epochs, $128 \times 128$ pilot `1,000 / 200 / 200`).
  - **Tier 2 (Google Colab GPU):** Portable notebook runner `notebooks/exp0004_colab_runner.ipynb` for full Gate 1/Gate 2 sweeps or $256 \times 256$ pilot ($K_{\mathrm{cut}} = 24$).
  - **Tier 3 (Advisor Linux GPU Server):** Identical YAML CLI (`python -m fd_gnn.train --config ... --data-root ...`) for unattended multi-seed confirmation and full-dataset runs.
- **Prerequisites before first Phase C run:** Gate 0 (`tests/test_fd_gnn_physics.py` + 2-sample dry run) $100\%$ PASS, verified `06_Experiments/EXP-0004/manifests/manifest_audit.json` (`cross_split_family_overlap == 0`), and explicit project-lead approval recorded in `06_Experiments/EXP-0004/Plan.md` §8.
- **Completion condition:** Approved `EXP-0004/Plan.md` frozen; all Phase C runs (including any failures or deviations) appended to `06_Experiments/EXP-0004/Run_Log.md`; objective metrics separated from interpretation in `06_Experiments/EXP-0004/Result.md`; empirical go/no-go evidence reported against `B0`, `B2`, and `DirectCNN`.
- **Scope & governance limits:** Experiment-local candidate evaluation only per `ADR-0003`; no `00_Project_Core/` modification, no automatic Method selection (requires a separate accepted ADR after verified results), no promotion of unaudited sources, and full preservation of `EV-0007` epistemic boundaries on `DATA-0001`.


## NA-0014 — Advisor review of `EXP-0004/Result.md` and next experimental milestone selection

- **Status:** proposed (active next step)
- **Owner:** project lead (advisor presentation and scope decision), with Codex/Antigravity support for approved follow-on engineering
- **Date:** 2026-12-17
- **Trigger:** Completion of `EXP-0004` Gate 0/1/2 single-seed ($128 \times 128$) pilot runs on `DATA-0001` showing strong aerial (`litho`) superiority of `c2_g2` ($18.0\times$ lower `NMSE` than `DirectCNN`, $-16.2\%$ vs. `b0`, $-23.0\%$ vs. `c2_l0`, $1.41 \times 10^{-7}$ shift equivariance), strong `-74.0%` `resist` `NMSE` reduction over `b0`, and an identified `resist` gap vs. `DirectCNN` driven by quadratic `SOCS-FFT` bandlimit + slow 2-scalar sigmoid bias convergence.
- **Purpose:** Review `06_Experiments/EXP-0004/Result.md` with the advisor and select the next bounded milestone among:
  1. Adding optional pre-resized RAM/SSD caching to `MetalSetDataset` (removing the ~$58\,\mathrm{s/epoch}$ CPU PNG bottleneck) and running 3-seed confirmation (`42`, `123`, `456`) and/or $256 \times 256$ (`K_cut=24`) scale-up;
  2. Designing and preregistering (`EXP-0005`) a shift-equivariant nonlinear resist stage (fixing the scalar-sigmoid background floor or testing a lightweight circular-padded resist readout downstream of `FD-GNN` aerial intensity) to test whether exact symmetry + `DirectCNN`-level `resist` accuracy can be achieved simultaneously;
  3. Acquiring or simulating thick-mask (`M3D`) or variable-optical-condition ($\alpha$) lithography data to evaluate `METHOD-0003` beyond `DATA-0001`'s single fixed condition.
- **Completion condition:** Project lead selects the next bounded follow-on action and, if strategic Method selection is ever sought, initiates a separate `ADR-####` after multi-seed verification.
- **Scope & governance limits:** Forward-only Core scope; no automatic promotion of `METHOD-0003` to `selected` and no `00_Project_Core/` modification.
