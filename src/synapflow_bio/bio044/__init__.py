"""SynapGenesis Bio 0.4.4 package (Scale S 4,096 neurons, English Only, BIO-0034 / BIO-0035)."""

from .char_codec import BASE_TOKENS, EnglishCharCodec044, SpikeDecodeResult044
from .config import PROVENANCE_MATRIX, Provenance, ProvenancePolicy, SynapGenesis044Config
from .probes import (
    build_64_entity_templates,
    diagnose_wm_5way,
    eval_ridge_probe,
    exact_entity_end_index,
    extract_entity_states,
)
from .substrate import EpCueRecord, FrameSeal044, SynapGenesis044Substrate

__all__ = [
    "BASE_TOKENS",
    "EnglishCharCodec044",
    "EpCueRecord",
    "FrameSeal044",
    "PROVENANCE_MATRIX",
    "Provenance",
    "ProvenancePolicy",
    "SpikeDecodeResult044",
    "SynapGenesis044Config",
    "SynapGenesis044Substrate",
    "build_64_entity_templates",
    "diagnose_wm_5way",
    "eval_ridge_probe",
    "exact_entity_end_index",
    "extract_entity_states",
]
