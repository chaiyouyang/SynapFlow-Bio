"""SynapGenesis Bio 0.4.5 package (Scale S 4,096 neurons, English Only, BIO-0038 / BIO-0039)."""

from .char_codec import BASE_TOKENS, EnglishCharCodec045, SpikeDecodeResult045, make_pos_tie_rng
from .config import PROVENANCE_MATRIX, Provenance, ProvenancePolicy, SynapGenesis045Config
from .probes import (
    build_disjoint_prefix_suffix_templates,
    cluster_bootstrap_ci,
    cosine_sim_np,
    effective_rank_np,
    eval_ridge_probe,
    exact_entity_end_index,
    extract_entity_states,
    fit_ridge_weights,
    wilson_ci,
)
from .substrate import EpCueRecord045, FrameSeal045, SynapGenesis045Substrate

__all__ = [
    "BASE_TOKENS",
    "EnglishCharCodec045",
    "EpCueRecord045",
    "FrameSeal045",
    "PROVENANCE_MATRIX",
    "Provenance",
    "ProvenancePolicy",
    "SpikeDecodeResult045",
    "SynapGenesis045Config",
    "SynapGenesis045Substrate",
    "build_disjoint_prefix_suffix_templates",
    "cluster_bootstrap_ci",
    "cosine_sim_np",
    "effective_rank_np",
    "eval_ridge_probe",
    "exact_entity_end_index",
    "extract_entity_states",
    "fit_ridge_weights",
    "make_pos_tie_rng",
    "wilson_ci",
]
