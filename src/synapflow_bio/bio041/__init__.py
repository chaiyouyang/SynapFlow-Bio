"""SynapFlow Bio 0.4.1: Pure spiking substrate with single-path delay, E/I balance, and e-prop local learning."""

from .char_codec import EnglishCharCodec041, SpikeDecodeResult
from .config import Bio041Config, PROVENANCE_MATRIX, Provenance, ProvenancePolicy
from .substrate import SpikingSubstrate041

__all__ = [
    "Bio041Config",
    "EnglishCharCodec041",
    "PROVENANCE_MATRIX",
    "Provenance",
    "ProvenancePolicy",
    "SpikeDecodeResult",
    "SpikingSubstrate041",
]
