"""SynapFlow Bio 0.4 — Unified Self-Organizing Recurrent Spiking Neural Substrate.

Strictly:
  - Zero Transformer / Zero pretrained weights / Zero global backpropagation
  - Zero hardcoded semantic/intent strings or string-slot retrieval (`slot_texts`)
  - English-only character-level I/O preserving spaces, punctuation, capitalization
  - Scale S default: 4,096 neurons, 131,072 synapses, 4 branches, 4 WM slots, 4,096 EP slots
"""

from synapflow_bio.bio04.char_codec import EnglishCharCodec
from synapflow_bio.bio04.config import (
    PROVENANCE_MATRIX,
    Bio04Config,
    Provenance,
    ProvenanceTuple,
)
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate

__all__ = [
    "Bio04Config",
    "EnglishCharCodec",
    "PROVENANCE_MATRIX",
    "Provenance",
    "ProvenanceTuple",
    "UnifiedBioSubstrate",
]
