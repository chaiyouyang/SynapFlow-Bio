"""SynapFlow Bio 0.4.2 (SynapGenesis): pure spiking substrate with population coding, on-policy 4-action PBWM, and strict anti-bypass."""

from .char_codec import EnglishCharCodec042, SpikeDecodeResult042
from .config import PROVENANCE_MATRIX, Provenance, ProvenancePolicy, SynapGenesisConfig
from .substrate import FrameSeal042, SynapGenesisSubstrate

__all__ = [
    "EnglishCharCodec042",
    "FrameSeal042",
    "PROVENANCE_MATRIX",
    "Provenance",
    "ProvenancePolicy",
    "SpikeDecodeResult042",
    "SynapGenesisConfig",
    "SynapGenesisSubstrate",
]
