"""SynapGenesis Bio 0.4.6 isolated package (BIO-0042 / BIO-0043 / BIO-D24)."""

from .char_codec import EnglishCharCodec046, SpikeDecodeResult046, make_pos_tie_rng
from .config import PROVENANCE_MATRIX, REGION_NAMES, Provenance, ProvenancePolicy, SynapGenesis046Config
from .probes import (
    build_disjoint_prefix_suffix_templates,
    cluster_bootstrap_ci,
    cosine_sim_np,
    effective_rank_np,
    eval_ridge_probe,
    evaluate_ep_separability,
    exact_entity_end_index,
    extract_entity_states,
    fit_ridge_weights,
    ngram_baseline_bpc,
    wilson_ci,
)
from .substrate import EpCueRecord046, FrameSeal046, SynapGenesis046Substrate

__all__ = [
    "EnglishCharCodec046",
    "EpCueRecord046",
    "FrameSeal046",
    "PROVENANCE_MATRIX",
    "Provenance",
    "ProvenancePolicy",
    "REGION_NAMES",
    "SpikeDecodeResult046",
    "SynapGenesis046Config",
    "SynapGenesis046Substrate",
    "build_disjoint_prefix_suffix_templates",
    "cluster_bootstrap_ci",
    "cosine_sim_np",
    "effective_rank_np",
    "eval_ridge_probe",
    "evaluate_ep_separability",
    "exact_entity_end_index",
    "extract_entity_states",
    "fit_ridge_weights",
    "make_pos_tie_rng",
    "ngram_baseline_bpc",
    "wilson_ci",
]
