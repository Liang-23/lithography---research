---
schema_version: "1.0"
id: METHOD-0003
type: method-design
title: "Mask-conditioned Effective Mode Frequency-Difference GNN"
lifecycle_status: draft
authority_class: working
authority_scope: candidate-method-only
created_by: ai
content_origin: ai-assisted
created_at: 2026-10-14
updated_at: 2026-12-17
owner: project-lead
review_status: pending-user-review
reviewed_by:
approved_by:
approval_ref: "2026-12-15 advisor feasibility review and 2026-12-16 project-lead approval of EXP-0004/Plan.md; EXP-0004 Gate 0/1/2 pilot completed 2026-12-17; candidate-only, not Method selection or ADR acceptance"
core_alignment: pass
method_state: tested
source_ids: [SRC-0016, SRC-0017, SRC-0018]
data_ids: [DATA-0001]
evidence_ids: []
physics_constraint_ids: []
hypothesis_ids: []
experiment_ids: [EXP-0004]
decision_ids: []
supersedes:
superseded_by:
exclude_from_synthesis: false
---

# Mask-conditioned Effective Mode FD-GNN (`METHOD-0003`)

## 1. Status, Governance, and Core Alignment

- **Current state:** `method_state: tested`, `lifecycle_status: draft`, `authority_class: working`, `authority_scope: candidate-method-only`, `decision_ids: []`, `experiment_ids: [EXP-0004]`. `EXP-0004` completed single-seed (`seed=42`) Gate 0, Gate 1 ($128 \times 128$ `litho`), and Gate 2 ($128 \times 128$ `resist` `W5` probe) on Tier 2 Google Colab Pro `NVIDIA L4` (`06_Experiments/EXP-0004/Result.md`, `Run_Log.md`). `METHOD-0003` remains a tested draft candidate only and is NOT selected.
- **No Method selection and no ADR:** Under `ADR-0003` and `AGENTS.md` §10/§12, specifying a candidate Method and evaluating it inside a preregistered experiment (`EXP-0004`) does **not** select `METHOD-0003` as the project's canonical Method or establish a persistent strategic default. Any future promotion to `selected` requires verified empirical evidence, a separate `ADR-####`, and explicit project-lead approval.
- **Independent candidates preserved:** `METHOD-0001` (Architecture 3 kernel-prediction optical renderer) and `METHOD-0002` (direct-pairwise Frequency Difference Neural Interaction Graph, FD-NIG) remain unchanged and independent candidates.
- **Epistemic boundaries:**
  - `SRC-0016` (MPNN), `SRC-0017` (GIN), and `SRC-0018` (Deep Sets), along with `BG-0003`–`BG-0005`, remain `unreviewed` candidate background with no local PDFs and zero `EV-####` claim promotion.
  - All `NA-0011` and `NA-0012` architectural derivations (`W1`–`W6` diagnostics, `Alt 1`–`Alt 4` design alternatives, `Encoder` $\beta$ global context, and associated theorems/lemmas) remain `content_origin: ai-assisted` theoretical analysis until tested empirically under `EXP-0004`.
  - Per `EV-0007`, `DATA-0001` (`MetalSet`) lacks explicit optical/process parameters $\alpha$, and the physical units and exact simulator provenance of local PNG files remain unverified (`data_state: registered`, `review_status: unreviewed`).
- **Core alignment and explicit boundaries (`00_Project_Core`):**
  - **Forward-only scope:** End-to-end one-pass forward surrogate mapping a 2D mask layout $M$ to an output image. Explicitly excludes `ILT`, mask optimization, mask generation, and gradient trust certification.
  - **Fixed implicit optical conditions:** Because `DATA-0001` omits optical and process parameters $\alpha$, this specification operates under a single implicit fixed optical setting and makes no optical-condition generalization claim.
  - **Output stages:** Aerial image (`litho`, treated provisionally as an unverified grayscale aerial-intensity proxy per `EV-0007`) is the primary supervision target. The `resist` channel is included solely as a conditional `W5` nonlinearity probe in `EXP-0004` (testing both pure `SOCS-FFT` and `SOCS-FFT` plus a 2-scalar shift-equivariant sigmoid calibration). Wafer-stage modeling is deferred.
  - **Physics-integration placement:** `METHOD-0003` embeds partially coherent bilinear optical structure directly inside a differentiable forward renderer (`physics_constraint_ids: []`, `hypothesis_ids: []`), rather than enforcing a post-prediction projection operator. Its relationship to Core's post-prediction physical correction and distillation framing (`Project_Overview.md` §6–§7) remains an open evaluation question prior to any strategic selection.
- **Canonical architecture diagrams (non-clickable inline-code references):**
  - `docs/architecture_diagrams/fig1_end_to_end_pipeline_zh.pdf` — end-to-end forward pipeline, `G2` side-channel, `Alt 4` `SOCS-FFT` rendering, `W5`/`B0` framing, and backpropagation loop.
  - `docs/architecture_diagrams/fig2_dual_stream_mpnn_core_zh.pdf` — single-round `Alt 1` Dual-Stream equivariant MPNN and bidirectional $D_q$ 4-point trispectrum phase-closure contraction.
  - `docs/architecture_diagrams/fig3_gnn_topology_25nodes_zh.pdf` — illustrative 25-node $(F_k, P_{k,l}, D_q)$ three-node topology showing Frequency–Pair incidence and Pair–Difference $q = k - l$ routing.

## 2. Frozen FFT Convention, Active Pupil Disk, and `Alt 4` `SOCS-FFT` Renderer (`W3` + `W6` Resolution)

### 2.1 Forward Mask Spectrum and Active Pupil Disk

Given a batch of 2D real-valued spatial masks $M \in \mathbb{R}^{B \times H \times W}$ scaled to $[0, 1]$, the frozen forward spectrum uses the resolution-invariant Fourier-series convention (implemented in `src/fd_gnn/fft_ops.py` as `mask_to_spectrum`):

$$
A(k) = \frac{1}{HW}\operatorname{fftshift}\!\big(\mathcal{F}[M](k)\big)
$$

In PyTorch, this is computed as `torch.fft.fftshift(torch.fft.fft2(M, norm="backward"), dim=(-2, -1)) / (H * W)`, preserving input floating/complex precision (`float32` $\to$ `complex64`, or `float64` $\to$ `complex128` in verification tests).

Active Frequency Nodes are restricted to a circular pupil disk strictly inside the open Nyquist box $(-H/2, H/2) \times (-W/2, W/2)$:

$$
\mathcal{K}_{\mathrm{pupil}} = \left\{k = (k_y, k_x) \in \mathbb{Z}^2 : \lVert k \rVert_2 = \sqrt{k_y^2 + k_x^2} \le K_{\mathrm{cut}}\right\}
$$

- **Default cutoffs:** $K_{\mathrm{cut}} = 16$ at $128 \times 128$ (pilot resolution) and $K_{\mathrm{cut}} = 24$ at $256 \times 256$ (scale-up resolution). Because $K_{\mathrm{cut}} < \min(H, W)/2$, active frequencies never touch the Nyquist boundary, ensuring exact discrete integer-shift behavior.
- **Normalized absolute coordinates:** Every Frequency Node $F_k$ uses normalized absolute coordinates $\widetilde{k} = (\widetilde{k}_x, \widetilde{k}_y) = (k_x / K_{\mathrm{cut}},\, k_y / K_{\mathrm{cut}}) \in [-1, 1]^2$. **Zero real-space coordinates $(x, y)$** are supplied to any layer of `METHOD-0003`.
- **Pupil support:** Effective modes vanish identically outside the active disk: $b_r(k; M) = 0$ for all $k \notin \mathcal{K}_{\mathrm{pupil}}$ and $r = 1, \dots, R$.

### 2.2 Exact Decoupled $2\times$ Frequency Zero-Padded `Alt 4` `SOCS-FFT` Renderer

Let $\mathbf{b}(k; M) = [b_1(k; M), \dots, b_R(k; M)]^\top \in \mathbb{C}^R$ denote the $R$ mask-conditioned complex effective modes predicted per active frequency node ($R = 12$ default in `EXP-0004`). The induced rank-$R$ Hermitian positive-semidefinite (PSD) bilinear kernel and modulated frequency fields are:

$$
K_{\mathrm{eff}}(k, l; M) = \sum_{r=1}^{R} b_r(k; M)\,b_r^*(l; M), \qquad \psi_r(k) = b_r(k; M)\,A(k)
$$

Because $K_{\mathrm{eff}}$ is already rank-$R$ factorized, restricting the **renderer** sum to a sparse pair set $\mathcal{P} \subsetneq \mathcal{K}_{\mathrm{pupil}} \times \mathcal{K}_{\mathrm{pupil}}$ applies a binary Hadamard mask $M_{\mathcal{P}} \odot K_{\mathrm{eff}}$ that destroys guaranteed PSD nonnegativity (`W3`, e.g., the 1D $N = 4$ counterexample yielding $I_{\mathcal{P}}(2) = -0.25 < 0$ from a valid rank-$1$ kernel), risks Hermitian symmetry loss, and incurs $O(\lvert\mathcal{P}\rvert R)$ truncation bias. Furthermore, the quadratic difference frequency $q = k - l$ doubles spectral bandwidth ($q_{\max} = 2 K_{\mathrm{cut}}$), causing wrap-around aliasing on unpadded circular grids (`W6`).

`METHOD-0003` resolves both `W3` and `W6` by **decoupling sparse internal GNN message passing ($\mathcal{P}$) from the exact all-pairs `Alt 4` `SOCS-FFT` renderer** (`SOCSFFTRenderer(grid_size, pupil_coords_yx, pad_factor=2)` in `src/fd_gnn/fft_ops.py`):

1. **Frequency-domain pointwise multiplication:** Compute $\psi_r(k) = b_r(k; M)\,A(k)$ on $\mathcal{K}_{\mathrm{pupil}}$ (shape $(B, N, R)$, complex).
2. **$2\times$ centered frequency zero-padding:** Scatter $\psi_r(k)$ onto a centered $2H \times 2W$ zero-padded frequency grid $\psi_{r,\mathrm{pad}}$ of shape $(B, R, 2H, 2W)$ (with center offsets $(2H - H)/2 + (k_y + H/2)$ and $(2W - W)/2 + (k_x + W/2)$).
3. **2D inverse FFT to spatial complex fields:** Apply `torch.fft.ifft2(torch.fft.ifftshift(psi_pad, dim=(-2, -1)), norm="forward")` to obtain $R$ coherent spatial fields $E_r(x)$ on the $2H \times 2W$ spatial grid (`norm="forward"` guarantees exact amplitude consistency across `pad_factor=1` and `pad_factor=2` under the $\frac{1}{HW}$ forward convention).
4. **Spatial squared-magnitude accumulation and subsampling:** Compute the padded intensity and sample the original $H \times W$ grid at `[::2, ::2]`:

$$
E_r(x) = \mathcal{F}_{\mathrm{fwd}}^{-1}\!\left[\operatorname{ifftshift}\!\big(\psi_{r,\mathrm{pad}}\big)\right](x), \qquad I_{\mathrm{pad}}(x) = \sum_{r=1}^{R} \lvert E_r(x) \rvert^2 \ge 0, \qquad I(x) = I_{\mathrm{pad}}[::2,\,::2]
$$

- **Mandatory optical operation order:** Frequency multiplication $\psi_r = b_r \odot A$ $\to$ 2D `IFFT` to complex spatial field $E_r(x)$ $\to$ spatial $\lvert \cdot \rvert^2$ and summation over $r = 1, \dots, R$. **Never** take $\lvert \cdot \rvert^2$ before `IFFT` (doing so computes spatial autocorrelation by the Wiener–Khinchin theorem and erases optical interference phases).
- **Guarantees and complexity:** Output $I(x)$ is algebraically guaranteed real, Hermitian-consistent, strictly nonnegative ($I(x) \ge 0$ everywhere), and free of $2\times$ quadratic bandwidth wrap-around aliasing, at $O(R\,HW \log(HW))$ time and $O(R\,HW)$ memory. A separate `SparsePairRenderer` is implemented strictly as a `W3` diagnostic control, not as the candidate renderer.

## 3. Strict Three-Node Graph Topology and Shift-Invariant Sparse Stencil (`src/fd_gnn/graph_builder.py`)

`METHOD-0003` strictly preserves the three-node topology $(F_k, P_{k,l}, D_q)$ with Frequency–Pair incidence and Pair–Difference $q = k - l$ routing:

- **Node types:** Frequency Nodes $F_k$ ($k \in \mathcal{K}_{\mathrm{pupil}}$), Pair Nodes $P_{k,l}$ ($(k,l) \in \mathcal{P}$), and Difference Nodes $D_q$ ($q = k - l \in \mathcal{Q}$).
- **Forbidden additions:** **Zero $F$–$F$ edges, zero $F$–$D$ edges, zero $D$–$D$ edges, and zero 4th node type.**
- **Translation-invariant, transpose-symmetric multi-scale offset stencil $\mathcal{P}$:** Rather than selecting pairs by mask-dependent magnitude rankings (which attach most frequencies to the DC hub $F_0$, driving `W4` over-squashing and risking mask-dependent topology), $\mathcal{P}$ is generated from a fixed symmetric multi-scale offset set $\mathcal{Q}_{\mathrm{stencil}}$ satisfying $q \in \mathcal{Q}_{\mathrm{stencil}} \iff -q \in \mathcal{Q}_{\mathrm{stencil}}$:

$$
\mathcal{P} = \left\{(k, l) \in \mathcal{K}_{\mathrm{pupil}} \times \mathcal{K}_{\mathrm{pupil}} : k \neq l,\; q = k - l \in \mathcal{Q}_{\mathrm{stencil}}\right\}
$$

Default stencil offsets are $(\pm 1, 0), (0, \pm 1), (\pm 1, \pm 1), (\pm 2, 0), (0, \pm 2), (\pm 2, \pm 2), (\pm 4, 0), (0, \pm 4), (\pm 4, \pm 4), (\pm 8, 0), (0, \pm 8)$ filtered by $\lVert q \rVert_2 \le 2 K_{\mathrm{cut}}$. Both directed pairs $(k,l)$ and $(l,k)$ are materialized in `PupilFrequencyGraph` (`pair_k_idx`, `pair_l_idx`, `pair_q_idx`, `pair_q_norm`, `node_deg`, mean log-degree $\delta = \frac{1}{N}\sum_{k=1}^{N}\log(d_k + 1)$).

This stencil guarantees:
1. Exact pair-set shift-invariance $\mathcal{P}(M') = \mathcal{P}(M)$ for all mask translations;
2. Exact transpose symmetry $(k, l) \in \mathcal{P} \iff (l, k) \in \mathcal{P}$ with distinct target-oriented messages for $+q$ and $-q$;
3. High pair multiplicity per active Difference Node $D_q$, enabling non-trivial 4-point trispectrum phase closure; and
4. Uniform multi-scale connectivity that avoids $F_0$ star-hub collapse (`W4`).

**Mandatory topology diagnostics (`compute_c2_diagnostics`):** Report full 2-hop reachability $C_2^{\mathrm{full}}$, DC-removed 2-hop reachability $C_2^{\setminus\{0\}}$, and spectral-energy-weighted 2-hop coverage:

$$
C_2^{\mathrm{energy}} = \frac{\sum_{k \in \mathcal{K}_{\mathrm{pupil}}} \lvert A(k) \rvert^2 \sum_{j \in \mathcal{R}_2(k)} \lvert A(j) \rvert^2}{\left(\sum_{k \in \mathcal{K}_{\mathrm{full}}} \lvert A(k) \rvert^2\right)^2}
$$

along with active node count $N$, directed pair count $\lvert\mathcal{P}\rvert$, active Difference Node count $\lvert\mathcal{Q}\rvert$, and min/mean $D_q$ multiplicity.

## 4. Resolved `Alt 1` Dual-Stream Equivariant MPNN and $D_q$ 4-Point Trispectrum (`W1` + `W2` + `W4`)

### 4.1 Symmetry Foundations (`content_origin: ai-assisted`)

Under a spatial mask translation $M'(x) = M(x - \Delta)$ (for integer circular shifts $\Delta \in \mathbb{Z}^2$, or continuous shifts on strictly bandlimited spectra), the spectrum and Known Pair Product transform as $A'(k) = e^{-i 2\pi k \cdot \Delta} A(k)$ and $p'_{k,l} = A'(k)(A'(l))^* = e^{-i 2\pi q \cdot \Delta} p_{k,l}$ with $q = k - l$. Because $p_{k,l}$ already carries $100\%$ of the required $1\Delta$ spatial shift ramp, exact aerial-image shift-equivariance $I'(x) = I(x - \Delta)$ is guaranteed when $\mathcal{P}(M') = \mathcal{P}(M)$ and the predicted effective modes are strictly $0\Delta$ shift-invariant: $\mathbf{b}(k; M') = \mathbf{b}(k; M)$ (up to any $k$-independent unitary gauge $U(\Delta) \in U(R)$). Conversely, making $\mathbf{b}(k; M)$ transform as $e^{-i 2\pi k \cdot \Delta}$ creates the **$2\Delta$ double-shift trap** ($I'(x) = I(x - 2\Delta)$).

Two subtle failure modes identified in `NA-0011` dictate the internal MPNN design:
- **Flat-Connection Holonomy Collapse (Lemma 1):** Transporting $z_l^{\mathrm{eq},(0)} \propto A(l)$ solely via normalized $p_{k,l} / (\lvert p_{k,l} \rvert + \epsilon)$ cancels $\arg A(l)$ identically at every hop ($A^*(l)A(l) = \lvert A(l) \rvert^2 \in \mathbb{R}_{\ge 0}$), yielding trivial cycle holonomy and $100\%$ blindness to per-frequency phase scrambling.
- **3-Point Bispectrum Failure (Lemma 2):** The 3-point bispectrum $B_{k,l} = A(k)A^*(l)A^*(q)$ breaks global-phase invariance under $A \mapsto e^{i\phi_0}A$ (flipping sign under real polarity inversion $M \mapsto -M$, where physical intensity is invariant) and vanishes identically whenever $A(q) = 0$ (e.g., odd-harmonic masks).

### 4.2 Exact $T = 2$ Round, 5-Step `Alt 1` Message-Passing Equations (`src/fd_gnn/layers.py`)

Each Frequency Node $F_k$ maintains a strictly $0\Delta$ shift- and global-phase-invariant real stream $h_k^{\mathrm{inv},(t)} \in \mathbb{R}^{d_{\mathrm{inv}}}$ and an $e^{-i 2\pi k \cdot \Delta}$-equivariant complex stream $z_k^{\mathrm{eq},(t)} \in \mathbb{C}^{d_{\mathrm{eq}}}$. Each Difference Node $D_q$ maintains an active $e^{-i 2\pi q \cdot \Delta}$-equivariant, global-phase-invariant complex state $d_q^{\mathrm{eq},(t)} \in \mathbb{C}^{d_q}$. Stabilizer $\epsilon = 10^{-8}$ is applied throughout.

1. **Step 1 — Dual-Stream Initialization ($t = 0$):**

$$
h_k^{\mathrm{inv},(0)} = \operatorname{MLP}_{\mathrm{init}}\!\big(\lvert A(k) \rvert,\; \log(\lvert A(k) \rvert + \epsilon),\; \widetilde{k}_x,\; \widetilde{k}_y\big) \in \mathbb{R}^{d_{\mathrm{inv}}}, \qquad z_k^{\mathrm{eq},(0)} = A(k)\,\mathbf{u}_\theta(\widetilde{k}_x, \widetilde{k}_y) \in \mathbb{C}^{d_{\mathrm{eq}}}
$$

where $\mathbf{u}_\theta : \mathbb{R}^2 \to \mathbb{C}^{d_{\mathrm{eq}}}$ is a coordinate MLP emitting real/imaginary components.

2. **Step 2 — Bidirectional $P_{k',l'} \to D_q \to P_{k,l}$ 4-Point Trispectrum Contraction:**
   Using the deterministic Known Pair Product $p_{k,l} = A(k)A^*(l)$, each Difference Node $D_q$ scatters-adds all incident pairs $P_{k',l'} \to D_q$ ($k' - l' = q$) weighted by strictly invariant weights $\omega_{k',l'}^{\mathrm{inv},(t)} = \operatorname{MLP}_\omega^{(t)}\!\big(h_{k'}^{\mathrm{inv},(t)}, h_{l'}^{\mathrm{inv},(t)}, \lvert p_{k',l'} \rvert, \log(\lvert p_{k',l'} \rvert + \epsilon), \widetilde{k}', \widetilde{l}', \widetilde{q}\big)$, and gathers back to every pair $P_{k,l}$ sharing $q = k - l$:

$$
d_q^{\mathrm{eq},(t)} = \sum_{P_{k',l'} \to D_q} \omega_{k',l'}^{\mathrm{inv},(t)}\,p_{k',l'} \in \mathbb{C}^{d_q}, \qquad \tau_{k,l}^{(t)} = \frac{p_{k,l}^*}{\lvert p_{k,l} \rvert + \epsilon}\,d_q^{\mathrm{eq},(t)} = \sum_{P_{k',l'} \to D_q} \omega_{k',l'}^{\mathrm{inv},(t)}\,\frac{p_{k,l}^*\,p_{k',l'}}{\lvert p_{k,l} \rvert + \epsilon} \in \mathbb{C}^{d_q}
$$

This contraction guarantees four properties simultaneously:
- **Exact $0\Delta$ shift-invariance:** $p_{k,l}^{\prime\,*} d_q^{\prime\,\mathrm{eq},(t)} = e^{+i 2\pi q \cdot \Delta} e^{-i 2\pi q \cdot \Delta} p_{k,l}^* d_q^{\mathrm{eq},(t)} = p_{k,l}^* d_q^{\mathrm{eq},(t)}$.
- **Exact global-phase and polarity invariance:** Each term $p_{k,l}^* p_{k',l'} = A^*(k)A(l)A(k')A^*(l')$ carries two $A$ and two $A^*$ factors, remaining invariant under $A \mapsto e^{i\phi_0}A$ and $M \mapsto -M$.
- **Non-trivial relative-phase sensitivity even when $A(q) = 0$:** Depends only on co-difference pairs $(k,l)$ and $(k',l')$ sharing $q$, never on $A(q)$ directly.
- **Active $D_q$ shortcut at linear $O(\lvert\mathcal{P}\rvert d_q)$ cost (`W4`):** Activates previously passive Difference Nodes strictly inside the 3-node $q = k - l$ topology, bypassing DC-hub $F_0$ over-squashing.

3. **Step 3 — Target-Oriented $\pm q$ Edge Descriptors (`W2` Orientation Fix):**
   Because both $(k,l)$ and $(l,k)$ are directed edges in $\mathcal{P}$, the target-oriented invariant edge descriptors explicitly separate $+q$ (into $F_k$) from $-q$ (into $F_l$):

$$
e_{k \leftarrow l}^{\mathrm{inv},(t)} = \left[\operatorname{Re}\tau_{k,l}^{(t)},\; \operatorname{Im}\tau_{k,l}^{(t)},\; \lvert p_{k,l} \rvert,\; \log(\lvert p_{k,l} \rvert + \epsilon),\; \widetilde{q}_x,\; \widetilde{q}_y,\; \widetilde{k}_x,\; \widetilde{k}_y,\; \widetilde{l}_x,\; \widetilde{l}_y\right]
$$

$$
e_{l \leftarrow k}^{\mathrm{inv},(t)} = \left[\operatorname{Re}\tau_{l,k}^{(t)},\; \operatorname{Im}\tau_{l,k}^{(t)},\; \lvert p_{k,l} \rvert,\; \log(\lvert p_{k,l} \rvert + \epsilon),\; -\widetilde{q}_x,\; -\widetilde{q}_y,\; \widetilde{l}_x,\; \widetilde{l}_y,\; \widetilde{k}_x,\; \widetilde{k}_y\right]
$$

with $\tau_{l,k}^{(t)} = \frac{p_{k,l}}{\lvert p_{k,l} \rvert + \epsilon} d_{-q}^{\mathrm{eq},(t)}$.

4. **Step 4 — Parallel Invariant and Equivariant Aggregation and Residual Updates:**
   - **Invariant stream (Guarded PNA, resolving `W2` cardinality/energy blindness):** Form directed messages $m_{k \leftarrow l}^{\mathrm{inv},(t)} = \operatorname{MLP}_m^{(t)}\!\big(h_k^{\mathrm{inv},(t)}, h_l^{\mathrm{inv},(t)}, e_{k \leftarrow l}^{\mathrm{inv},(t)}\big)$ and aggregate incoming edges into $F_k$ using `sum`, `mean`, guarded `std` ($\sqrt{\max(\operatorname{Var}, 10^{-12})}$), masked `max` (defaulting to $0$ if $d_k = 0$), and shift-invariant dynamic GATv2-style `attn`. Scale the aggregated vector with three guarded log-degree scalers:

$$
s(d_k) \in \left\{1,\; \frac{\log(d_k + 1)}{\delta},\; \frac{\delta}{\log(d_k + 1) + \epsilon}\right\}, \qquad d_k = \lvert \mathcal{N}(k) \rvert
$$

   and concatenate normalized degree $d_k / N$ into the LayerNorm + MLP residual update for $h_k^{\mathrm{inv},(t+1)}$.
   - **Equivariant complex stream (Phase Transport + Smooth `soft-modulus` + Bias-Free $W_{\mathbb{C}}$):** Transport neighbor complex states to $k$'s equivariant frame and modulate by shift- and global-phase-invariant complex edge weights $\psi_{k \leftarrow l}^{\mathrm{inv},(t)}$ conditioned on $(h_k^{\mathrm{inv},(t)}, h_l^{\mathrm{inv},(t)}, e_{k \leftarrow l}^{\mathrm{inv},(t)})$:

$$
v_{k \leftarrow l}^{(t)} = \frac{p_{k,l}}{\lvert p_{k,l} \rvert + \epsilon}\,z_l^{\mathrm{eq},(t)}, \qquad w_{k \leftarrow l}^{(t)} = \psi_{k \leftarrow l}^{\mathrm{inv},(t)} \odot v_{k \leftarrow l}^{(t)}
$$

   Aggregate $w_{k \leftarrow l}^{(t)}$ into $F_k$ using three strictly $U(1)$-equivariant operators: unnormalized complex `sum`, shift-invariant dynamic `attn`, and **smooth `soft-modulus` pooling**:

$$
\beta_{k \leftarrow l, c} = \frac{\exp\!\big(\lvert v_{k \leftarrow l, c}^{(t)} \rvert / \tau\big)}{\sum_{l' \in \mathcal{N}(k)} \exp\!\big(\lvert v_{k \leftarrow l', c}^{(t)} \rvert / \tau\big)}, \qquad m_{k, c}^{\mathrm{softmod}} = \sum_{l \in \mathcal{N}(k)} \beta_{k \leftarrow l, c}\,w_{k \leftarrow l, c}^{(t)}
$$

   Hard `modulus-argmax` is explicitly rejected because conjugate symmetry ($\lvert A(-l) \rvert = \lvert A(l) \rvert$) produces tied moduli whose 1-ULP floating-point rounding causes $O(1)$ discontinuities under rotation. Concatenate the three aggregated complex branches into $m_k^{\mathrm{eq}} \in \mathbb{C}^{3 d_{\mathrm{eq}}}$ and apply a magnitude-gated complex residual update with a **strictly bias-free** complex linear map $W_{\mathbb{C}}$ (`bias=False`):

$$
z_k^{\mathrm{eq},(t+1)} = z_k^{\mathrm{eq},(t)} + g_\theta\!\big(h_k^{\mathrm{inv},(t+1)},\; \lvert m_k^{\mathrm{eq}} \rvert\big) \odot \big(W_{\mathbb{C}}\,m_k^{\mathrm{eq}}\big)
$$

   **Hard equivariant-stream prohibitions:** Adding any complex bias $+b_{\mathbb{C}}$ or applying ReLU/elementwise max to raw $[\operatorname{Re}, \operatorname{Im}]$ channels is strictly forbidden because it destroys $e^{-i 2\pi k \cdot \Delta}$-equivariance, global-phase equivariance, and $U(1)$ phase integrity (Chimera phasor failure).

5. **Step 5 — Exact $0\Delta$ Contraction into Shared Mode Head $G_\theta$ ($t = T = 2$):**

$$
u_k^{(T)} = \frac{A^*(k)}{\lvert A(k) \rvert + \epsilon}\,z_k^{\mathrm{eq},(T)} \in \mathbb{C}^{d_{\mathrm{eq}}}
$$

Under spatial shift, $e^{+i 2\pi k \cdot \Delta} e^{-i 2\pi k \cdot \Delta} = 1$; under global phase $A \mapsto e^{i\phi_0}A$, $e^{-i\phi_0} e^{+i\phi_0} = 1$ (since $z_k^{\mathrm{eq},(0)} \propto A(k)$ and $W_{\mathbb{C}}$ is bias-free). The shared Mode Head $G_\theta$ consumes strictly $0\Delta$ shift-invariant and global-phase-invariant features and emits $2R$ real channels interpreted as $R$ complex effective modes:

$$
\mathbf{b}(k; M) = G_\theta\!\left(h_k^{\mathrm{inv},(T)},\; \operatorname{Re}u_k^{(T)},\; \operatorname{Im}u_k^{(T)},\; g_M^{\mathrm{inv}}\right) \in \mathbb{C}^{R}
$$

All edge cases ($\lvert p_{k,l} \rvert = 0$, $\lvert A(k) \rvert = 0$, $d_k = 0$) remain smooth, finite, and differentiable via $+\epsilon$. An optional pure-invariant ablation (`use_equivariant_stream=False`) drops $z_k^{\mathrm{eq}}$ while keeping $h_k^{\mathrm{inv}}$ and $\tau_{k,l}^{(t)}$.

## 5. Resolved Shift-Invariant `G2` (Encoder $\beta$) Global Context Side-Channel (`NA-0012`, `src/fd_gnn/global_context.py`)

Global context is computed **strictly per mask** (never pooled across mini-batch samples) and enters solely as a **side-channel concatenated into $G_\theta$** (zero 4th node type and zero added graph edges):

- **Explicit rejection of shift-variant Encoder $\alpha$:** Feeding raw $[\operatorname{Re}A(j), \operatorname{Im}A(j), \widetilde{j}_x, \widetilde{j}_y]$ directly into a real 2D CNN or real global pooling induces arbitrary shift-variant drift under spatial translation $M(x - \Delta)$ because each frequency rotates by a different ramp $e^{-i 2\pi j \cdot \Delta}$. Encoder $\alpha$ is therefore rejected.
- **Resolved `G2` (`ShiftInvariantG2Encoder`, Encoder $\beta$):** Extracts five strictly $0\Delta$ shift- and global-phase-invariant full-spectrum channels on the complete $H \times W$ spectrum grid:

$$
X_{\mathrm{spec}}^{\mathrm{inv}}(j) = \left[\lvert A(j) \rvert,\; \log(\lvert A(j) \rvert + \epsilon),\; \lvert A(j) \rvert^2,\; \widetilde{j}_x,\; \widetilde{j}_y\right] \in \mathbb{R}^{5}
$$

processed by a lightweight strided 2D spectral CNN (GroupNorm + SiLU) followed by global spatial `mean` and `max` pooling and an MLP to produce $g_M^{\mathrm{spectrum,inv}} \in \mathbb{R}^{d_g}$, concatenated with every active Frequency Node's local summary inside $G_\theta$.
- **Controlled global-context comparators:**
  - `L0` (local-only): $g_M$ omitted from $G_\theta$.
  - `G1` (`ShiftInvariantG1Encoder`): Per-mask degree-weighted `mean`, `max`, and `sum` readout + MLP over the strictly invariant active-node summaries $(h_j^{\mathrm{inv},(T)}, \operatorname{Re}u_j^{(T)}, \operatorname{Im}u_j^{(T)})$ across $j \in \mathcal{K}_{\mathrm{pupil}}$.

## 6. Tensor Contract, Mandatory `B0` Static Baseline, and Controlled Ablation Ladder (`W5`)

### 6.1 End-to-End Tensor & Interface Contract

| Stage | Module (`src/fd_gnn/`) | Tensor / Object | Shape | Dtype / Domain | Invariance / Equivariance |
|---|---|---|---|---|---|
| Spatial mask input | `dataset.py` | $M$ | $(B, H, W)$ | `float32`, $[0, 1]$ | $M(x - \Delta)$ |
| Forward mask spectrum | `fft_ops.py` | $A(k)$ | $(B, H, W)$ | `complex64` (`complex128` in tests) | $e^{-i 2\pi k \cdot \Delta} A(k)$ |
| Active pupil nodes | `graph_builder.py` | $A_{\mathrm{active}},\, \widetilde{k}$ | $(B, N),\, (N, 2)$ | `complex64`, `float32` in $[-1, 1]^2$ | Fixed disk $\mathcal{K}_{\mathrm{pupil}}$ |
| Directed pair stencil | `graph_builder.py` | `pair_k_idx`, `pair_l_idx`, `pair_q_idx` | $(\lvert\mathcal{P}\rvert,)$ | `int64`, transpose-symmetric | $\mathcal{P}(M') = \mathcal{P}(M)$ |
| Dual-stream node states | `layers.py` | $h_k^{\mathrm{inv},(t)},\, z_k^{\mathrm{eq},(t)}$ | $(B, N, d_{\mathrm{inv}}),\, (B, N, d_{\mathrm{eq}})$ | `float32`, `complex64` | $0\Delta$ inv / $e^{-i 2\pi k \cdot \Delta}$ eq |
| Bidirectional $D_q$ closure | `layers.py` | $d_q^{\mathrm{eq},(t)},\, \tau_{k,l}^{(t)}$ | $(B, \lvert\mathcal{Q}\rvert, d_q),\, (B, \lvert\mathcal{P}\rvert, d_q)$ | `complex64` | $e^{-i 2\pi q \cdot \Delta}$ eq / $0\Delta$ inv |
| Global context side-channel | `global_context.py` | $g_M^{\mathrm{inv}}$ (`G1` or `G2`) | $(B, d_g)$ | `float32`, per-mask | Strictly $0\Delta$ & global-phase inv |
| Effective modes | `models.py` | $\mathbf{b}(k; M)$ | $(B, N, R)$ | `complex64` ($0$ outside $\mathcal{K}_{\mathrm{pupil}}$) | Strictly $0\Delta$ & global-phase inv |
| `Alt 4` `SOCS-FFT` output | `fft_ops.py` | $I(x)$ | $(B, H, W)$ | `float32`, real and $I(x) \ge 0$ | Exact $1\Delta$ shift-eq & global-phase inv |

### 6.2 Mandatory `B0` Baseline and Controlled Ablation Ladder (`W5`)

Under fixed optical conditions in thin-mask Hopkins imaging, the physical Transmission Cross-Coefficient (`TCC`) is mask-independent (`W5`). Mask-conditioned effective modes $b_r(k; M)$ add capacity that is physically warranted only when modeling nonlinearities (e.g., thick-mask `M3D` effects, resist/wafer behavior, or varying optical parameters $\alpha$). Moreover, because $\mathbf{b}(k; M) \mapsto U(M)\mathbf{b}(k; M)$ for any unitary $U(M) \in U(R)$ leaves $K_{\mathrm{eff}}(k, l; M)$ invariant, individual mode channels are unidentifiable and must be evaluated via rendered image metrics, contour/edge metrics, and difference-frequency spectral error $E(q)$ rather than channel-wise matching.

Accordingly, `METHOD-0003` mandates the following controlled comparison ladder (implemented in `src/fd_gnn/models.py` and preregistered in `EXP-0004`):

| Model ID | Class (`src/fd_gnn/models.py`) | Description | Diagnostic Role |
|---|---|---|---|
| `B0` | `StaticSOCSBaseline` | Learnable mask-independent static modes $b_r(k) \in \mathbb{C}^{N \times R}$ + `Alt 4` `SOCS-FFT` | **Mandatory `W5` fixed-optics sanity check**; GNN models must beat `B0` on held-out mask families |
| `B2` | `NaiveAttnMaxFDGNN` | 2-round MP on raw $[\operatorname{Re}, \operatorname{Im}]$ channels with softmax `attn` + elementwise `max` | Controlled `W1`/`W2` ablation intentionally retaining symmetry/orientation failure modes |
| `C2-L0` | `FDGNNModel` (`global_context="none"`) | `Alt 1` Dual-Stream MPNN + $D_q$ trispectrum + `Alt 4` `SOCS-FFT` (local-only) | Isolates `Alt 1` gain over `B2` and serves as `L0` control for `NA-0012` |
| `C2-G1` | `FDGNNModel` (`global_context="g1"`) | `Alt 1` Dual-Stream MPNN + `ShiftInvariantG1Encoder` + `Alt 4` `SOCS-FFT` | Isolates graph-pooled global context vs. `L0` and `G2` |
| `C2-G2` | `FDGNNModel` (`global_context="g2"`) | `Alt 1` Dual-Stream MPNN + `ShiftInvariantG2Encoder` (Encoder $\beta$) + `Alt 4` `SOCS-FFT` | **Primary candidate bundle** combining `Alt 1` + `G2` + `Alt 4` |
| `DirectCNN` | `DirectCNNBaseline` | Compact 4-block residual spatial CNN/UNet-lite (~matched parameter budget) | Pure data-driven spatial surrogate baseline |
| `W3` Diagnostic | `SparsePairRenderer` | Sparse-$\mathcal{P}$ renderer evaluated on identical learned $b_r(k; M)$ vs. `Alt 4` `SOCS-FFT` | Quantifies `W3` sparse-Hadamard truncation bias and negative-intensity failure |

*(Note: Earlier scalar Candidate A `B1`, $s_k = \sum_{l \in \mathcal{N}(k)} w_\theta(k - l) p_{k,l} = A(k)(w_\theta * A^*)(k)$, is documented as a theoretically superseded linear-factorization variant and is not prioritized ahead of `B0`/`B2` in `EXP-0004`.)*

For the conditional `W5` `resist` nonlinearity probe in `EXP-0004` Gate 2 only, `FDGNNModel` and `StaticSOCSBaseline` support an optional `resist_sigmoid_head=True` mode applying a strictly shift-equivariant 2-scalar pointwise map $\hat{I}_{\mathrm{resist}}(x) = \sigma(a\,I_{\mathrm{SOCS}}(x) + c)$ alongside pure `SOCS-FFT` (`resist_sigmoid_head=False`).

## 7. Training, Inference, Complexity, and Failure / Rollback Conditions

- **End-to-end training:** Supervised solely on final image loss (no individual effective-mode ground-truth labels). Gradients flow end-to-end via Wirtinger differentiation through $\lvert E_r \rvert^2 \to \mathcal{F}_{\mathrm{fwd}}^{-1} \to b_r \odot A \to G_\theta \to$ (`ShiftInvariantG2Encoder`, `Alt 1` Dual-Stream layers, and bidirectional $D_q$ weights $\operatorname{MLP}_\omega^{(t)}$). All complex operations run in `float32` / `complex64` (never `fp16` complex under AMP).
- **One-pass forward inference:** Single forward pass from $M$ to $I(x)$ without per-mask iterative optimization or external post-processing.
- **Complexity:** Internal MP scales as $O(T\,\lvert\mathcal{P}\rvert(d_{\mathrm{inv}} + d_q + d_{\mathrm{eq}}))$, `Alt 4` `SOCS-FFT` rendering scales as $O(R\,HW \log(HW))$ time and $O(R\,HW)$ memory, and `G2` adds a compact strided 2D CNN over $5 \times H \times W$.
- **Failure and rollback conditions:** Candidate `METHOD-0003` is flagged for rejection or scope revision if (i) Gate 0 physics/symmetry tests fail, (ii) `C2-G2` fails to beat `B0` on both held-out `litho` and the `W5` `resist` nonlinearity probe, or (iii) runtime/memory exceeds practical surrogate limits relative to `DirectCNN` without compensating accuracy or physical-behavior gains. Rollback defaults cleanly to `B0`, `DirectCNN`, or independent candidates `METHOD-0001` / `METHOD-0002` without modifying `00_Project_Core/` or requiring an ADR.
