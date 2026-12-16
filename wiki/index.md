---
title: "Wiki Index"
type: index
authority_class: derived
authority_scope: wiki-navigation-only
last_updated: 2026-12-15
---

# Wiki Index

## Overview

- [[overview|Overview]] — canonical human-readable synthesis of the project flow

## Sources

- [[deep-generative-prior-for-first-order-inverse-optimization|Deep Generative Prior for First Order Inverse Optimization]] — `SRC-0001`; source-checked preprint on DGP for inverse optimization, retained with explicit forward-only scope limits
- [[physics-consistent-machine-learning-with-output-projection-onto-physical-manifolds|Physics-consistent machine learning with output projection onto physical manifolds]] — `SRC-0002`; concise human digest of the source method, results, limits, and Human Audit status; complete reconstruction is canonical and claims remain unverified
- [[newpinns|NewPINNs: Physics-Informing Neural Networks Using Conventional Solvers for Partial Differential Equations]] — `SRC-0003`; Human-audited `EV-0001`–`EV-0003` on dynamic solver-loss feedback, direct neural evaluation, and solver-inherited limitations
- [[padm-physics-aware-diffusion-model-for-attenuation-correction|PADM: A Physics-aware Diffusion Model for Attenuation Correction]] — `SRC-0004`; bounded verified transfer/internal-physics mechanisms; user's priority candidate reference for conditional diffusion＋U-Net, with paired-target and iterative-inference limits retained
- [[hard-constrained-deep-learning-for-climate-downscaling|Hard-Constrained Deep Learning for Climate Downscaling]] — `SRC-0005`; retained reading takeaway: stricter constraint satisfaction need not improve reference accuracy, illustrated by NorESM mismatch; further deep reading deferred, claims remain source-reported
- [[adaptive-correction-for-ensuring-conservation-laws-in-neural-operators|Adaptive Correction for Ensuring Conservation Laws in Neural Operators]] — `SRC-0006`; learnable terminal conservation correction and projection-damage evidence
- [[hard-conservation-correctors-can-hide-a-degrading-model|Hard conservation correctors can hide a degrading model when training autoregressive emulators]] — `SRC-0007`; retained takeaway: corrected outputs do not establish learned raw-model capability; deeper reading deferred, distillation idea explicitly untested
- [[solver-integrated-adversarial-attacking-and-training-of-neural-operators|Solver-Integrated Adversarial Attacking and Training of Neural Operators]] — `SRC-0008`; retained takeaway: physical information can guide sample selection and reference outcomes; solver is this paper's implementation, project integration remains unresolved
- [[deep-epidemiological-modeling-by-black-box-knowledge-distillation|Deep Epidemiological Modeling by Black-box Knowledge Distillation]] — `SRC-0009`; familiar Teacher–Student target-learning mechanism understood; deeper reading deferred, moving to SRC-0011; claims remain unverified
- [[enggenenet-transient-heat-conduction|EngGeneNet transient heat-conduction surrogate]] — `SRC-0010`; retained takeaway: known physical relationships can participate in internal computation and remain at inference; low-cost lithography integration is an untested possibility
- [[physicscorrect|PhysicsCorrect: A Training-Free Approach for Stable Neural PDE Simulations]] — `SRC-0011`; retained takeaway: cache a fixed residual-to-correction operator under suitable discretization and configuration; familiar correction framework, claims remain unverified
- [[pinet|Pinet: Optimizing hard-constrained neural networks with orthogonal projection layers]] — `SRC-0012`; retained takeaway: loss on projected outputs and gradients through Projection; raw learning and lithography value remain to be tested
- [[dc3|DC3: A learning method for optimization with hard constraints]] — `SRC-0013`; retained takeaway: partial prediction with equation completion; training without optimal labels requires a known objective and constraints

- [[neural-message-passing-for-quantum-chemistry|Neural Message Passing for Quantum Chemistry]] — `SRC-0016`; abstract-level Message Passing foundations; full-text audit pending
- [[how-powerful-are-graph-neural-networks|How Powerful are Graph Neural Networks?]] — `SRC-0017`; Aggregation Expressivity; unverified for lithography
- [[deep-sets|Deep Sets]] — `SRC-0018`; Set Aggregation Theory; unverified for lithography

## Entities

## Concepts

- [[Forward Computational Lithography Simulation]] — the forward prediction task and its input/output boundary
- [[High-dimensional AI Surrogate]] — the end-to-end surrogate required by the project
- [[Physics Knowledge Integration]] — the central research question and design tension
- [[Output-level Physical Correction]] — a candidate correction location after neural prediction
- [[Physics-defined Solution Space Projection]] — a candidate physically meaningful correction mechanism
- [[Projection-based Knowledge Distillation]] — a candidate path for transferring corrected knowledge back into the surrogate
- [[Neural Representation Learning]] — the representation capability the project seeks to preserve
- [[concepts/Amortized Projection and Solver Distillation|Amortized Projection and Solver Distillation]] — corpus-relative distinctions between solver transfer, amortization, and dependency removal
- [[concepts/High-dimensional Safe Correction|High-dimensional Safe Correction]] — safety requirements and failure modes for spatial correction

## Syntheses

- [[padm-physics-transfer-low-data-lithography|从 PADM 与物理知识回传到低数据光刻预测]] — 从项目的高维预测、输出端 correction 与知识回传出发，解释 diffusion 如何承载学习及少量 parameters 生成图像的表达边界；HYP-0001–HYP-0003 均为 draft
- [[output-projection-project-positioning|Output Projection and Project Positioning]] — semantic digest of the draft `BG-0001` comparison: occupied space, project distinctions, projection limits, and Source-relative unresolved questions
- [[corrected-target-and-teacher-student-transfer|Corrected-target and Teacher-student Transfer]] — corpus-relative comparison of corrected targets, teacher signals, and deployment dependency
- [[amortized-projection-and-solver-distillation|Amortized Projection and Solver Distillation]] — corpus-relative comparison of solver removal, retained correction, and amortization
- [[high-dimensional-safe-correction|High-dimensional Safe Correction]] — spatial-output evidence, damaging-correction modes, and unresolved safeguards
- [[three-topic-architecture-and-occupancy-map|Three-topic Architecture and Occupancy Map]] — cross-paper mechanism and inference-dependency map
- [[fd-gnn-effective-mode-feature-aggregation|FD-GNN Effective Mode Feature Aggregation]] — 2026-12-15 converged candidate synthesis for `METHOD-0003` (`specified`, draft/unselected): `Alt 1` Dual-Stream MPNN with bidirectional $D_q$ 4-point trispectrum, Shift-Invariant `G2` side-channel, decoupled `Alt 4` `SOCS-FFT`, `W1`–`W6` resolution with mandatory `B0` baseline, `DATA-0001` $D_4$+translation family audit, and draft `EXP-0004` plan awaiting approval
