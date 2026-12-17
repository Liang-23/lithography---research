---
schema_version: "1.0"
id: PROJECT-STATE
type: project-status
lifecycle_status: active
authority_class: derived
authority_scope: current-status-summary-only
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
source_ids: [SRC-0001, SRC-0002, SRC-0003, SRC-0004, SRC-0005, SRC-0006, SRC-0007, SRC-0008, SRC-0009, SRC-0010, SRC-0011, SRC-0012, SRC-0013, SRC-0014, SRC-0015, SRC-0016, SRC-0017, SRC-0018]
data_ids: [DATA-0001]
hypothesis_ids: [HYP-0001, HYP-0002, HYP-0003]
method_ids: [METHOD-0001, METHOD-0002, METHOD-0003]
experiment_ids: [EXP-0001, EXP-0002, EXP-0003, EXP-0004]
decision_ids: [ADR-0001, ADR-0002, ADR-0003, ADR-0004]
exclude_from_synthesis: false
---

# Current State

## Current phase

`METHOD-0003 tested candidate (method_state: tested, draft/candidate-method-only; NOT selected); EXP-0004 completed all 10 single-seed (seed=42) Gate 1 (128x128 litho) and Gate 2 (128x128 resist W5 probe) runs on Tier 2 Google Colab Pro NVIDIA L4 (06_Experiments/EXP-0004/Result.md & Run_Log.md). No Method selected, no ADR created, EV-0007 remains unverified, and no Core file modified.`

**Latest bounded update, 2026-12-17:** `EXP-0004` completed Gate 0 ($13/13$ tests PASS) and all $10$ preregistered single-seed (`seed=42`) formal pilot runs (`RUN-EXP-0004-001`–`010`) on Tier 2 Google Colab Pro `NVIDIA L4` ($22.03\,\mathrm{GiB}$ VRAM, commit `ec8cbab`, `1,000 / 200 / 200` family-disjoint `DATA-0001` `MetalSet` splits, `0` failed runs). Canonical observations and separated interpretations are recorded in `06_Experiments/EXP-0004/Result.md` and `Run_Log.md`, advancing `METHOD-0003` from `specified` to `tested` (`lifecycle_status: draft`, `candidate-method-only`, no ADR created per `ADR-0003`):
- **Gate 1 (`litho`, $128 \times 128$, $200$ unseen families):** `c2_g2` achieved `NMSE` $0.0129\%$ ($-16.17\%$ vs. static `b0` $0.0154\%$, clearing the $\ge 10\%$ threshold; $-23.03\%$ vs. `c2_l0` $0.0168\%$; and $18.0\times$ lower than parameter-matched `direct_cnn` $0.2321\%$), with exact $1\Delta$ shift equivariance ($1.41 \times 10^{-7}$, $0.0\%$ shifted degradation), exact global-phase invariance ($1.22 \times 10^{-7}$), and $0.00\%$ negative intensity (vs. `SparsePairRenderer` $31.12\%$ negative pixels). Symmetry-breaking `b2` attained lower unshifted `NMSE` ($0.0103\%$) at the cost of $+15.6\%$ shifted degradation ($0.0119\%$), $5.99 \times 10^{-3}$ shift error, and $10.24\%$ phase error.
- **Gate 2 (`resist` `W5` probe, $128 \times 128$, $200$ unseen families):** Under pure `SOCS-FFT`, `c2_g2` cut `b0`'s `NMSE` by $-74.01\%$ ($25.22\% \to 6.56\%$), lifted `SSIM` ($0.428 \to 0.799$) and `contour_iou` ($72.8\% \to 86.3\%$), and preserved $2.26 \times 10^{-7}$ shift equivariance and $0.00\%$ negative intensity (vs. `SparsePairRenderer` $36.98\%$ negative pixels). Adding the 2-scalar `ResistSigmoidHead` lifted `c2_g2` `contour_iou` to $90.59\%$ ($-42.63\%$ `NMSE` vs. `b0_sigmoid`), but slow bias convergence left a $0.0547$ dark-background floor ($22.13\%$ `NMSE`). Parameter-matched spatial `direct_cnn` led `resist` pixel accuracy ($0.46\%$ `NMSE`, $94.88\%$ IoU) while exhibiting $3.95\%$ shift error ($+9.1\%$ shifted `NMSE` loss) and $100\%$ polarity-flip error.
- **Epistemic & Wiki status:** Results are bounded to single-seed $128 \times 128$ single-condition `DATA-0001` (`EV-0007` remains `unverified`; `alpha` absent). Semantic Wiki projection updated `wiki/syntheses/fd-gnn-effective-mode-feature-aggregation.md`, `wiki/overview.md`, and `wiki/log.md`. `NA-0013` is `completed`; `NA-0014` is `proposed` for advisor review and follow-on scope decision.

**Previous 2026-12-16 checkpoint (retained as historical context):** Following TriBody (`PKT-0004`/`PKT-0004B`) code hardening by local Codex (`gpt-6.3-astra`) and independent Hub verification ($13/13$ Gate 0 tests PASS in `tests/test_fd_gnn_physics.py`, real `MetalSet` `c2_g2` smoke train/eval PASS, and zero-leakage `scripts/pack_metalset_pilot.py --dry-run` validating all $1{,}400$ pilot quadruples / $5{,}600$ PNGs / $589{,}125{,}913$ bytes), the project lead explicitly approved and froze `06_Experiments/EXP-0004/Plan.md` (`experiment_state: preregistered`, `approval_status: approved`, `plan_frozen_at: 2026-12-16`) and authorized Tier 2 Google Colab Pro (`L4 GPU`) Gate 1 execution. `06_Experiments/EXP-0004/Run_Log.md` is initialized as an append-only ledger; `06_Experiments/Experiment_Register.md` and `08_Project_Status/Next_Action.md` (`NA-0013` $\to$ `in-progress`) are synchronized. Wiki projection: `no projection needed` (administrative plan freeze before empirical results exist). `METHOD-0003` remains a draft/specified candidate only (no Method selected, no new ADR per `ADR-0003`, no `00_Project_Core/` change, and `EV-0007` epistemic boundaries on `DATA-0001` remain intact).

**Latest bounded update, 2026-12-15:** Following advisor feasibility review sign-off to move `METHOD-0003` into real-data feasibility and `W1`–`W6` validation, `METHOD-0003` has been promoted from `concept` to `specified` (`lifecycle_status: draft`, `authority_class: working`, `authority_scope: candidate-method-only`, `decision_ids: []`, `experiment_ids: [EXP-0004]`). The specification freezes the Fourier-series FFT convention, active pupil disk $\mathcal{K}_{\mathrm{pupil}}$, decoupled $2\times$ frequency zero-padded `Alt 4` `SOCS-FFT` renderer (`W3`/`W6`), translation-invariant transpose-symmetric multi-scale offset stencil $\mathcal{P}$, $T = 2$ round `Alt 1` Dual-Stream equivariant MPNN with bidirectional $D_q$ 4-point trispectrum contraction $\tau_{k,l}^{(t)}$ (`W1`/`W2`/`W4`), Shift-Invariant `G2` (Encoder $\beta$) per-mask side-channel (`NA-0012`), and the mandatory `B0` static baseline plus controlled ablation ladder (`W5`). Three canonical Chinese architecture diagrams are archived verbatim under `docs/architecture_diagrams/` (`fig1_end_to_end_pipeline_zh.pdf`, `fig2_dual_stream_mpnn_core_zh.pdf`, `fig3_gnn_topology_25nodes_zh.pdf`). Under explicit user authorization for read-only MetalSet audit, portable relative-path family-grouped manifests (`full_train.csv` $13{,}138$ rows / `full_val.csv` $1{,}642$ rows / `full_test.csv` $1{,}642$ rows, plus unique-family `pilot_train.csv` $1{,}000$ / `pilot_val.csv` $200$ / `pilot_test.csv` $200$, and `manifest_audit.json` with verified SHA-256 hashes) have been frozen for `DATA-0001` / `EXP-0004` under `06_Experiments/EXP-0004/manifests/`. The audit verified $16{,}422$ exact 4-way matched quadruples ($50$ unmatched excluded), grouped layouts via canonical `.glp` $D_4$+translation geometry into $13{,}983$ canonical families (catching $22.35\%$ exact/symmetry duplicates with `cross_split_family_overlap == 0`), and logged 100-quadruple `uint8` pixel ranges (`pixelILT` $[0, 255]$ binary, `litho` $[0, 130]$ continuous, `resist` $[0, 255]$ continuous, `printed` $[0, 255]$ binary), while preserving `EV-0007` epistemic boundaries (optical parameters $\alpha$ remain absent; local PNG physical units and simulator provenance remain unverified). `06_Experiments/EXP-0004/Plan.md` is drafted (`experiment_state: draft`, `approval_status: awaiting-project-lead-approval`) covering Gate 0 physics/symmetry verification, Gate 1 `litho` aerial validation, conditional Gate 2 `resist` `W5` nonlinearity probe, and 3-tier compute escalation (local RTX 4060 / Colab / advisor GPU server); **Phase C training is NOT authorized until the project lead reviews and approves `EXP-0004/Plan.md`**. Phase B modular PyTorch code (`src/fd_gnn/`) and physics/symmetry verification tests (`tests/test_fd_gnn_physics.py`) are staged for Gate 0 readiness. `METHOD-0001` and `METHOD-0002` remain unchanged independent candidates; `SRC-0016`–`SRC-0018` remain unaudited background; `NA-0011`/`NA-0012` theoretical analyses remain `content_origin: ai-assisted`; no ADR was created (`ADR-0003` allows candidate specification and preregistered testing without Method selection); and no `00_Project_Core/` file was modified.

**Previous 2026-10-14 checkpoint (L0/G1/G2 global-context candidates, retained as historical context):** The project lead accepted the **research rationale and three candidate comparison architectures** L0/G1/G2, not a winning model, performance conclusion or persistent strategic choice. The existing Frequency--Pair--Difference three-node graph and $q = k - l$ final routing remain unchanged; the richer Pair-message/two-round Frequency-update pathway is a working conceptual alternative to the older Candidate A. Two-round coverage may be restricted by the sparse Pair graph; G1 pools available Frequency states while G2 independently encodes the complete input Mask Fourier spectrum. Global encoding is a side-input to the Effective Mode Generator, **not** an added graph node or edge. The proposed next design topic is preserving absolute Fourier coordinates, real/imaginary phase information and 2D structure in a lightweight full-spectrum encoder. Canonical details: `METHOD-0003` and `FD_GNN_Global_Context_Candidates_2026-10-14.md`; derived Wiki synthesis updated on this branch. No code or numeric experiment has run, source claims have not been promoted, and no Core/ADR changes were made.

**Previous 2026-10-14 checkpoint (retained as historical context):**
On 2026-10-14, the project lead **reviewed and approved the conceptual FD-GNN progress summary** (`FD_GNN_Effective_Mode_Progress_Review_2026-10-14.md`). The separate draft `METHOD-0003` describes a Mask-conditioned Effective Mode Generator operating on a full mask Fourier spectrum, known Pair Products $A(k)A^*(l)$, user-approved incident Pair-to-Frequency-Node hidden-feature access, and final physically routed $(k-l)=q$ pair-contribution aggregation. The first learnable frequency-difference-conditioned hidden aggregation $s_k=\sum_{l\in\mathcal N(k)}w_\theta(k-l)A(k)A^*(l)$ is **only a candidate for future validation**. It has not been implemented or tested and is not selected. The effective modes need not match identifiable optical coherent modes; the intended supervision is final aerial-image loss with one-pass generalization to new masks. `METHOD-0002` (direct pairwise) and `METHOD-0001` remain unchanged and independent. Official online versions of three foundational GNN papers were registered as `SRC-0016`–`SRC-0018` and classified as `BG-0003`–`BG-0005`; original PDF bytes are **not** present in GitHub, full-text audit is pending, and no Evidence was promoted. The registered source count is now 18, although older historical paragraphs below retain their original campaign snapshots. No experiment or Core change was authorized.

On 2026-10-11, `METHOD-0002` was documented as the independent draft candidate Frequency Difference Neural Interaction Graph (FD-NIG). It directly learns complex pairwise mask-frequency interactions routed by $q=k-l$, with explicit sparse-pair, discrete-index, Hermitian, nonnegative-output, and complexity requirements. The record does not select FD-NIG, create `HYP-0004`, authorize an experiment, freeze `DATA-0001`, or promote evidence. `METHOD-0001` remains unchanged.

On 2026-09-21 the latest architecture figure was translated into candidate records `METHOD-0001`, `DATA-0001`, and draft-blocked `EXP-0002`. The candidate keeps the reference branch and postpones the correction branch. Its first proposed implementation is `x_t, mask m, timestep t, optical condition alpha -> conditioned U-Net -> predicted kernel tensor B -> differentiable FFT renderer -> clean-image estimate`.

The external `D:\project\lithobench-main` audit found reusable direct-image data/training infrastructure and a tiny `Stage4SmokeUNet`, but no conditioned kernel-prediction U-Net or optical renderer. The external production U-Net module is empty. Existing kernel-like files have unknown semantics and are not integrated.

This is a preparation update only. `alpha` is absent from DATA-0001; the first plumbing test would use a documented constant and cannot test condition generalization. The exact `B` tensor contract, multi-kernel count/combination rule, FFT conventions, simulator contract, and Stage 2 physical constraint remain unresolved. No experiment has run and no scientific claim has been promoted.

On 2026-09-13, the user explicitly requested implementation of a bounded literature-to-hypothesis plan. BG-0002 and three draft Hypothesis records now capture the comparison questions for conditional diffusion, correction knowledge transfer, and high-fidelity label efficiency. The user's preference gives conditional diffusion with U-Net priority for investigation; it does not select an architecture or establish performance. The corresponding Chinese Wiki synthesis and PADM/ΠNet reading records expose the distinctions and missing conditions. All three Hypotheses remain draft and untested; no concrete lithography formula, dataset, simulator, Method, numerical threshold, or new Experiment was selected.

The registered corpus remains SRC-0001 through SRC-0013 (13 Sources). The user's reference to a fourteenth article is unresolved; no additional Source was inferred. Conversational mechanism reading does not change Human Audit or Evidence status.

Following the user's same-day reading feedback, the Chinese synthesis was reorganized around the existing Core flow from neural prediction to output correction, knowledge transfer, and independent deployment. BG-0002 and HYP-0002 record the user's output-stage preference, clarification that the proposed parameters are few physical parameters, and unresolved image-generation interfaces. This completes an explanatory/navigation revision only; all three Hypotheses remain draft, and no Method or physical relationship has been selected.

The project has an approved high-level research frame and requirements. On 2026-08-27, the user completed `NA-0005` and accepted the current governance structure and ownership boundaries. Governance remains canonical, the Wiki remains a downstream derived Markdown projection without scientific authority, and Obsidian Native Graph View visualizes actual `[[wikilinks]]`.

The approved three-topic literature campaign admitted eleven additional papers as `SRC-0003` through `SRC-0013`. Their canonical Source records contain Agent-complete Tier 2 full-text ingestion with exact locators and limitations. `SRC-0003` and `SRC-0004` have completed targeted project-lead Human Audits for pivotal claims P1-P4. The project lead explicitly approved `EV-0004` through `EV-0006` on 2026-09-01, and all three are verified within their recorded boundaries. `SRC-0005` through `SRC-0013` remain `human_audit_status: not-started` unless separately updated through their own audit workflow.

Human-readable Wiki source digests for all eleven Sources, three topic syntheses, and the cross-paper architecture/occupancy map have been projected and registered in `wiki/index.md` and `wiki/log.md`. The verified, bounded meaning of `EV-0001` through `EV-0003` is projected into the existing NewPINNs notes, and `EV-0004` through `EV-0006` are projected into the existing PADM source note, transfer concept/synthesis, and architecture/occupancy map without creating duplicate Wiki nodes. These Wiki artifacts remain derived navigation and synthesis; their authority comes only from the cited verified Evidence, not from Wiki placement or Graph prominence.

`EV-0001` verifies the bounded training-time mechanism: solver output participates in forward/loss computation, while backpropagation does not differentiate through the solver mapping. `EV-0002` verifies direct neural field prediction in the reported evaluation path without proving runtime speedup. `EV-0003` verifies solver-inherited limitations and reported stabilization measures without establishing exact feasibility or inference-time safety. These Evidence records do not establish lithography validity, select a Method, or change persistent scientific defaults.

`EV-0004` verifies privileged CT-conditioned attention/representation transfer to a NAC-only Student without corrected-output labels. `EV-0005` verifies internal attenuation-factor computation during diffusion without establishing exact constraint satisfaction or physical validity of learned fields. `EV-0006` verifies Teacher/CT removal from inference while iterative diffusion and the Student physics-aware path remain, without one-pass or measured-speedup proof. These Evidence records are Source-relative to PADM and do not establish lithography validity or select a project Method.

No specific physical constraint, data/simulator contract, implementable Method, or formal preregistered Experiment has been selected. `EXP-0001` is a draft/blocked planning record only and is not approved for execution.

## Administrative and Wiki status

- `NA-0005` governance and Wiki synchronization review: completed with explicit user confirmation on 2026-08-27.
- Project-specific root `AGENTS.md`: active and accepted as the project-wide Agent/governance owner.
- `Core_Governance.md`: confirmed as the canonical owner of the detailed Core Modification Gate; no Locked Core content was changed by this administrative update.
- `Context_Router.md`: accepted as the canonical owner of task-specific context routing.
- `Wiki_Workflow.md`: accepted as the canonical owner of detailed Wiki operations.
- Current State and Next Action remain the canonical administrative status records.
- Background, Source, Data, Evidence, Physics Constraint, Hypothesis, Method, Experiment, Decision, Quarantine, and Archive control layers: present.
- Useful legacy Wiki behavior—semantic ingestion, source/concept/entity notes, language preservation, query, review, overview synthesis, and integrity checks—has been reintegrated under current Governance.
- `wiki/` is the semantically derived human-readable layer; Governance IDs and canonical paths provide non-clickable traceability, while Wiki-internal `[[wikilinks]]` provide semantic navigation. Link-only projection and cross-plane Graph edges are now explicitly forbidden.
- Obsidian Native Graph View reads Markdown links directly. No custom rendering command is required.
- Rejected custom Graph proposal `ADR-0001`: retained as rejected for decision history.
- Accepted administrative architecture `ADR-0002`: Obsidian-native Wiki Graph.
- Accepted governance responsibility correction `ADR-0003`: one canonical owner per governance concern, ADRs limited to strategic/persistent decisions, and experiment-local Method testing governed by preregistered Experiment Plans.
- Governance workflow simulations completed: bounded source admission, blocked experiment-local planning, and a strategic ADR approval checkpoint. Each simulation preserved its authority boundary; no scientific claim or project default was promoted.
- Former `09_Knowledge_Graph/` module and empty `Relationship_Registry.yaml`: archived under `ARC-0001`; no accepted relationship data existed.
- `.obsidian/graph.json`: preserved as Obsidian's native display-settings file, with its search scoped to `path:wiki -file:index -file:log`; deterministic health now fails if this scope drifts or a Graph-producing link crosses the canonical/Wiki boundary.
- Initial Core-to-Wiki projection: `wiki/overview.md` plus seven concept notes linked from `wiki/index.md`.
- Three-topic literature campaign: eleven approved papers were lawfully acquired, registered, and admitted as `SRC-0003` through `SRC-0013`; all eleven canonical records are `tier2_review_status: agent-complete`. `SRC-0003` and `SRC-0004` targeted P1-P4 Human Audits are completed, and `EV-0001` through `EV-0006` are verified within their recorded Source-relative boundaries; the other nine Sources remain not started unless separately audited.
- External source Wiki notes: derived human digests exist for `SRC-0001` through `SRC-0013`. The `SRC-0003` through `SRC-0013` digests, three topic syntheses, and cross-paper architecture/occupancy map are indexed and logged. NewPINNs displays the verified boundaries from `EV-0001` through `EV-0003`, and PADM displays the verified boundaries from `EV-0004` through `EV-0006`; other claims retain their recorded Source-reported or unverified status. The complete Human-audited Pass 1 reconstruction for `SRC-0002` is stored in its canonical Source record, while the draft `BG-0001` comparison is semantically projected into a separate human-facing Wiki synthesis.
- Wiki bookkeeping: the earlier source reconciliation passed at its recorded date. The 2026-09-13 structural baseline has 15 pre-existing unresolved links to `High-dimensional AI Surrogate`; no cross-plane edges or Graph-scope errors were reported. These links were not repaired by creating speculative content.
- PADM-focused synthesis: BG-0002 and HYP-0001–HYP-0003 are draft records created under the explicit 2026-09-13 plan request; their human-readable explanation is projected into a Chinese Wiki synthesis. Source-language digests and existing Evidence states are preserved.

## Locked research frame

According to `00_Project_Core`:

- Task: forward computational lithography simulation.
- System: end-to-end high-dimensional AI surrogate.
- Core question: integrate physical knowledge while preserving neural representation capability.
- Data condition: limited high-fidelity advanced-node lithography data.
- Inference boundary: no required external filtering or post-processing module.
- Explicitly out of scope: `ILT`, mask optimization, mask generation, gradient trust certification.

The migration did not modify `Project_Overview.md`, `Research_Requirement.md`, or `Core_Governance.md`.

## Candidate families recorded in Core

These are candidate research directions, not selected or validated Methods:

- Output-level physical correction.
- Physics-defined solution space projection.
- Projection-based knowledge distillation.
- Event-triggered correction for non-differentiable or discontinuous physical relationships.

The derived Wiki preserves this candidate status.

## Unresolved scientific definitions

- Exact physical relationship $R(x,y)$.
- Valid solution set and correction/projection operator.
- Variables, units, tensor shapes, coordinate system, and output stage to constrain.
- Training-time versus inference-time correction behavior.
- Dataset and high-fidelity simulator provenance.
- Sample budget defining `limited data`.
- Split and OOD/process-condition protocol.
- Baselines, ablations, metrics, and success thresholds.
- Architecture and implementation.

## Registers, decisions, and experiments

- Registered sources: `SRC-0001` — *Deep Generative Prior for First Order Inverse Optimization*; source-checked for identity/integrity, with claims unverified and use bounded by the forward-only Core scope.
- Registered sources: `SRC-0002` — *Physics-consistent machine learning with output projection onto physical manifolds*; source-checked for identity/integrity, with its Human-audited Pass 1 reconstruction stored canonically and all scientific claims still unverified.
- Registered sources: `SRC-0003` through `SRC-0013` — the eleven project-lead-approved papers in the three-topic literature campaign; all are formally admitted and source-checked, and their Tier 2 Agent reviews are complete. `SRC-0003` and `SRC-0004` have completed targeted P1-P4 Human Audits; `SRC-0005` through `SRC-0013` remain unaudited.
- Registered data/simulators: `DATA-0001` remains `data_state: registered` / `review_status: unreviewed` (optical parameters $\alpha$ absent and local PNG simulator provenance/units unverified per `EV-0007`), with portable $D_4$+translation canonical family-grouped manifests ($16{,}422$ matched quadruples, $13{,}983$ families, $22.35\%$ duplicate/symmetry catch, `cross_split_family_overlap == 0`, SHA-256 hashes recorded in `EXP-0004/Plan.md` and `manifest_audit.json`) frozen specifically for `EXP-0004` under `06_Experiments/EXP-0004/manifests/`; no simulator contract is accepted.
- Verified Evidence: `EV-0001` (dynamic black-box solver response participates in loss; no backpropagation through $S$), `EV-0002` (direct neural field prediction in the reported evaluation path, without runtime proof), `EV-0003` (solver-inherited limitations and stabilization, without exact-feasibility or inference-safety proof), `EV-0004` (privileged CT-conditioned attention transfer to a CT-free Student), `EV-0005` (internal physics-aware attenuation-factor computation during diffusion), and `EV-0006` (privileged-input removal while iterative diffusion and the Student physics-aware path remain).
- Physics Constraints: none registered.
- Hypotheses: HYP-0001, HYP-0002, and HYP-0003 are registered as draft only; each records variables, conceptual comparisons, rejection conditions, and missing prerequisites. None is ready-to-test or supported.
- Method Designs: `METHOD-0001` (`candidate`), independent draft candidate `METHOD-0002` (FD-NIG, `candidate`), and `METHOD-0003` (Mask-conditioned Effective Mode FD-GNN, `tested`, candidate/draft; `EXP-0004` completed) are registered as candidates only; no Method is selected.
- Formal Experiments: `EXP-0001`, `EXP-0002`, and `EXP-0003` are draft/blocked planning records; `EXP-0004` (`METHOD-0003` real-data feasibility and `W1`–`W6` validation on `DATA-0001`) is `completed` (`RUN-EXP-0004-000`–`010` recorded in `Run_Log.md` and `Result.md`, `2026-12-17`; single-seed pilot completed, pending review and optional 3-seed verification).
- Accepted ADRs: `ADR-0002` (administrative Wiki/Obsidian architecture) and `ADR-0003` (governance responsibility and strategic/experiment decision boundary).
- Rejected ADRs: `ADR-0001` (custom relationship registry and Graph projection).
- Proposed ADRs: `ADR-0004` remains proposed, unapproved, and without effect on the current simulator state.
- Active separate relationship registries: none.
- Wiki source pages: derived human digests exist for `SRC-0001` through `SRC-0013`; the three campaign-topic syntheses and cross-paper architecture/occupancy map also exist. NewPINNs-related notes now expose the bounded verified state of `EV-0001` through `EV-0003`; the Wiki itself remains non-authoritative.

## Current blockers

1. `SRC-0003` and `SRC-0004` targeted P1-P4 Human Audits and their `EV-0001` through `EV-0006` verification are complete, but the remaining pivotal-Source set and audit order have not been fully recorded; `SRC-0005` through `SRC-0013` remain unaudited.
2. Verified `EV-0001` through `EV-0003` are bounded to NewPINNs' reported PDE/solver settings and do not establish a lithography relationship, universal solver-feedback superiority, deployment acceleration, exact feasibility, or inference-time safety.
3. No `PC-####` specification exists for a computable output constraint.
4. `DATA-0001` has portable family-grouped manifests frozen specifically for `EXP-0004`, but remains `data_state: registered` / `review_status: unreviewed` with absent optical conditions $\alpha$ and unverified local PNG simulator provenance (`EV-0007`); no project-wide simulator contract is accepted.
5. `EXP-0001`, `EXP-0002`, and `EXP-0003` remain draft/blocked planning records; `EXP-0004` completed all $10$ single-seed ($128 \times 128$) pilot runs on `DATA-0001` (`Result.md`), but remains `completed` (not `verified`) pending project-lead/advisor review, optional 3-seed confirmation, and follow-on scope decision (`NA-0014`).
6. For HYP-0001–HYP-0003, the first output stage, physical relationship, reference provenance, label-accounting rules, and acceptable accuracy/behavior/cost thresholds remain undefined. Draft creation resolves organization, not these scientific prerequisites.

## State update rule

Update this file only when one of the following occurs:

- a source/data record is formally admitted or its status changes materially;
- a Physics Constraint, Hypothesis, Method, or Experiment changes state;
- an ADR is accepted/rejected/superseded;
- a verified result changes what is currently known;
- an explicitly approved Core change is applied;
- a clearly bounded administrative phase is completed;
- downstream Wiki synchronization materially changes the documented human-navigation state.

Do not add speculative scientific ideas to Current State.
