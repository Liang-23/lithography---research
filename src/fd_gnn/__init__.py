"""FD-GNN Forward Computational Lithography Surrogate Package (METHOD-0003).

Implements the EXP-0004 candidate and the draft EXP-0005 ablations:
- Frozen Fourier-series FFT & Alt 4 decoupled 2x-padded SOCS-FFT renderer
- Shift-invariant, transpose-symmetric 3-node PupilFrequencyGraph (F_k, P_{k,l}, D_q)
- Alt 1 Dual-Stream Equivariant MPNN with bidirectional D_q 4-point trispectrum
- Constant G0, per-mask G1 / G2 and multi-band G2 with invariant FiLM
- B0 (Static SOCS), B2 (Naive Attn+Max), C2 variants and DirectCNN
- Optional scalar and circular convolutional resist readouts
"""

from __future__ import annotations

from .fft_ops import (
    SOCSFFTRenderer,
    SparsePairRenderer,
    hermitian_residual,
    mask_to_spectrum,
    reproduce_check_m5_counterexample,
    safe_complex_abs,
    spectrum_from_intensity,
)
from .global_context import (
    ConstantG0Encoder, ShiftInvariantG1Encoder, ShiftInvariantG2Encoder, ShiftInvariantMultiBandG2Encoder,
)
from .graph_builder import DEFAULT_MULTISCALE_OFFSETS, PupilFrequencyGraph
from .layers import Alt1DualStreamLayer, ComplexLinearNoBias, NaiveAttnMaxLayer
from .models import (
    CircularResistHead,
    DirectCNNBaseline,
    FDGNNModel,
    NaiveAttnMaxFDGNN,
    ResistAnchoredSigmoidHead,
    ResistSigmoidHead,
    StaticSOCSBaseline,
    build_model,
    count_parameters,
)

__all__ = [
    "DEFAULT_MULTISCALE_OFFSETS",
    "PupilFrequencyGraph",
    "SOCSFFTRenderer",
    "SparsePairRenderer",
    "mask_to_spectrum",
    "spectrum_from_intensity",
    "hermitian_residual",
    "safe_complex_abs",
    "reproduce_check_m5_counterexample",
    "ComplexLinearNoBias",
    "Alt1DualStreamLayer",
    "NaiveAttnMaxLayer",
    "ShiftInvariantG1Encoder",
    "ShiftInvariantG2Encoder",
    "ConstantG0Encoder",
    "ShiftInvariantMultiBandG2Encoder",
    "ResistAnchoredSigmoidHead",
    "CircularResistHead",
    "ResistSigmoidHead",
    "StaticSOCSBaseline",
    "FDGNNModel",
    "NaiveAttnMaxFDGNN",
    "DirectCNNBaseline",
    "build_model",
    "count_parameters",
]
