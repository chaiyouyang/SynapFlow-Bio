"""SynapGenesis Bio 0.5 / 0.5.1 (Candidate C & Matched-Budget Candidate A)."""

from .candidate_a import CandidateAMatchedSubstrate
from .config import Bio05Config, matched_budget_summary
from .datasets import (
    CoexistenceSequence,
    E0Sample,
    OneShotScenario,
    build_codex_5sentence_sequence,
    build_e0_benchmark,
    build_e2_counterfactual_swap_pairs,
    build_e2_scenarios,
)
from .hippocampus import HippocampalIndexPool05, HipStepTelemetry
from .substrate import Bio05CorticoIndexSubstrate

__all__ = [
    "Bio05Config",
    "Bio05CorticoIndexSubstrate",
    "CandidateAMatchedSubstrate",
    "CoexistenceSequence",
    "E0Sample",
    "HippocampalIndexPool05",
    "HipStepTelemetry",
    "OneShotScenario",
    "build_codex_5sentence_sequence",
    "build_e0_benchmark",
    "build_e2_counterfactual_swap_pairs",
    "build_e2_scenarios",
    "matched_budget_summary",
]
