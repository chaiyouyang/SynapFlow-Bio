"""SynapFlow Bio 0.4.3 (SynapGenesis): representation de-collapse, autonomous sprouting, mature protection, and continual learning."""

from .char_codec import EnglishCharCodec043, SpikeDecodeResult043
from .config import PROVENANCE_MATRIX, Provenance, ProvenancePolicy, SynapGenesis043Config
from .substrate import FrameSeal043, SynapGenesis043Substrate, compute_repr_metrics

__all__ = [
    "EnglishCharCodec043",
    "FrameSeal043",
    "PROVENANCE_MATRIX",
    "Provenance",
    "ProvenancePolicy",
    "SpikeDecodeResult043",
    "SynapGenesis043Config",
    "SynapGenesis043Substrate",
    "compute_repr_metrics",
]
