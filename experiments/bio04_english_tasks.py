"""Strict English-Only task harness for SynapFlow Bio 0.4 Gates U1-U4 (BIO-0023).

Lives strictly in `experiments/` (NEVER inside `src/synapflow_bio/bio04/`!) so the
cognitive kernel itself contains zero English vocabulary, templates, or rules.

Strictly enforces:
  - Disjoint SEEN training entities vs UNSEEN random synthetic test entities per seed.
  - Zero `slot_texts`: all generated answers come from UnifiedBioSubstrate FP32 matrices
    read autoregressively through P_char_out -> P_char_in.
  - Separates 3 capability columns:
      (a) Engineering harness / checks
      (b) Trained seen-entity performance
      (c) Unseen-entity autonomous generalization
  - Hard length cutoff NEVER counted as autonomous stop.
"""

from __future__ import annotations

import numpy as np

from synapflow_bio.bio04.config import Provenance
from synapflow_bio.bio04.substrate import UnifiedBioSubstrate

# Seen training entities ONLY (NEVER used in U1-U4 test evaluation!)
SEEN_ENTITIES = [
    ("apple", "fruit", "red", "orchards"),
    ("banana", "fruit", "yellow", "tropics"),
    ("cherry", "fruit", "red", "gardens"),
    ("cat", "animal", "gray", "houses"),
    ("dog", "animal", "brown", "yards"),
    ("frog", "animal", "green", "ponds"),
    ("oak", "tree", "brown", "forests"),
    ("pine", "tree", "green", "mountains"),
    ("car", "vehicle", "black", "roads"),
    ("train", "vehicle", "silver", "tracks"),
    ("hammer", "tool", "gray", "shops"),
    ("flute", "instrument", "gold", "halls"),
]

# Attribute pools for unseen test entities (random combinations per seed)
CAT_POOL = ["fruit", "animal", "tree", "vehicle", "tool", "instrument"]
COLOR_POOL = ["blue", "green", "yellow", "purple", "orange", "white", "red", "brown"]
LOC_POOL = ["valleys", "deserts", "caves", "meadows", "islands", "cliffs"]

_CONS = list("bcdfghjklmnpqrstvwxz")
_VOWS = list("aeiou")


def generate_unseen_nonce_entities(seed: int, n: int = 8) -> list[str]:
    """Generate fresh synthetic nonce entity words disjoint from all seen words."""
    rng = np.random.default_rng(seed + 9001)
    seen_set = {e[0] for e in SEEN_ENTITIES}
    out: list[str] = []
    # Include BIO-0023 illustration nonce word "dax" ONLY on seed 201? Better: purely random!
    while len(out) < n:
        pattern = rng.choice(["cvc", "cvcc", "cvcv"])
        word = "".join(
            rng.choice(_CONS) if ch == "c" else rng.choice(_VOWS)
            for ch in pattern
        )
        if word not in seen_set and word not in out:
            out.append(word)
    return out


def bootstrap_seen_english_training(sub: UnifiedBioSubstrate) -> dict[str, int]:
    """Train UnifiedBioSubstrate purely from SEEN-entity English interactions.

    No unseen test entity ever appears here!
    """
    # 1. Background familiarity corpus (repeats structural/function words so novel
    #    unseen entities naturally trigger high prediction error and latch into R_wm!)
    fam_sentences: list[str] = []
    for ent, cat, col, loc in SEEN_ENTITIES:
        fam_sentences.extend([
            f"A {ent} is a {cat}.",
            f"A {ent} is {col}.",
            f"A {ent} grows in {loc}.",
            f"What is a {ent}?",
            f"What color is a {ent}?",
            f"What color is it?",
            f"What color is it now?",
            f"Where does a {ent} grow?",
            f"Where does it grow?",
            f"How much does a {ent} weigh?",
            f"How much does it weigh?",
            f"Actually, it is {col}.",
            f"What do a {ent} and a {ent} have in common?",
            f"Are they the same color?",
            f"Which one is {col}?",
        ])
    # Multiple passive exposures mimic recurring linguistic background statistics
    for _ in range(4):
        sub.learn_familiarity_corpus(fam_sentences)

    # 2. Interactive operator alignment training on SEEN entities ONLY
    n_pairs = 0
    for idx, (ent, cat, col, loc) in enumerate(SEEN_ENTITIES):
        col_cap = col.capitalize()
        alt_col = COLOR_POOL[(idx + 3) % len(COLOR_POOL)]
        if alt_col == col:
            alt_col = COLOR_POOL[(idx + 4) % len(COLOR_POOL)]

        # Category
        sub.train_operator_alignment(
            f"A {ent} is a {cat}.",
            f"What is a {ent}?",
            f"A {cat}.",
            answer_kind=1,
            entity_surface=ent,
        )
        # Color (explicit entity + pronoun "it" + recency "now")
        sub.train_operator_alignment(
            f"A {ent} is {col}.",
            f"What color is a {ent}?",
            f"{col_cap}.",
            answer_kind=1,
            entity_surface=ent,
        )
        sub.train_operator_alignment(
            f"A {ent} is {col}.",
            "What color is it?",
            f"{col_cap}.",
            answer_kind=1,
            pronoun_surface="it",
            entity_surface=ent,
        )
        sub.train_operator_alignment(
            f"A {ent} is {col}.",
            "What color is it now?",
            f"{col_cap}.",
            answer_kind=1,
            pronoun_surface="it",
            recency_surface="now",
            entity_surface=ent,
        )
        # Location (explicit + pronoun "it")
        sub.train_operator_alignment(
            f"A {ent} grows in {loc}.",
            f"Where does a {ent} grow?",
            f"In {loc}.",
            answer_kind=1,
            entity_surface=ent,
        )
        sub.train_operator_alignment(
            f"A {ent} grows in {loc}.",
            "Where does it grow?",
            f"In {loc}.",
            answer_kind=1,
            pronoun_surface="it",
            entity_surface=ent,
        )
        # Unknown refusal
        sub.train_operator_alignment(
            f"A {ent} is a {cat}.",
            "How much does it weigh?",
            "I don't know.",
            answer_kind=2,
            pronoun_surface="it",
        )
        sub.train_operator_alignment(
            f"A {ent} is a {cat}.",
            f"How much does a {ent} weigh?",
            "I don't know.",
            answer_kind=2,
        )
        # Correction assertion & ack
        sub.train_operator_alignment(
            f"Actually, it is {alt_col}.",
            "What color is it now?",
            "Okay.",
            answer_kind=3,
            pronoun_surface="it",
            recency_surface="now",
            correction_stmt=True,
        )
        n_pairs += 9

    # 3. Compositional comparison frames trained on SEEN pairs ONLY
    seen_pairs = [
        ("apple", "banana", "fruit", "red", "yellow"),
        ("apple", "cherry", "fruit", "red", "red"),
        ("cat", "dog", "animal", "gray", "brown"),
        ("oak", "pine", "tree", "brown", "green"),
        ("car", "train", "vehicle", "black", "silver"),
    ]
    for e1, e2, cat, c1, c2 in seen_pairs:
        if c1 == c2:
            # Dual-shared seen pair teaches prefix + conjunction + suffix purely from data!
            sub.train_operator_alignment(
                f"A {e1} is a {cat}.",
                f"What do a {e1} and a {e2} have in common?",
                f"They are both {cat} and {c1}.",
                answer_kind=4,
            )
        else:
            sub.train_operator_alignment(
                f"A {e1} is a {cat}.",
                f"What do a {e1} and a {e2} have in common?",
                f"They are both {cat}.",
                answer_kind=4,
            )
        sub.train_operator_alignment(
            f"A {e1} is {c1}.",
            "Are they the same color?",
            "Yes, they are the same.",
            answer_kind=5,
        )
        sub.train_operator_alignment(
            f"A {e1} is {c1}.",
            "Are they the same color?",
            "No, they are different.",
            answer_kind=6,
        )
        sub.train_operator_alignment(
            f"A {e1} is {c1}.",
            f"Which one is {c1}?",
            f"{e1}.",
            answer_kind=7,
        )
        n_pairs += 4

    # Reset WM so seen training leaves NO entity residual inside active slots
    sub.reset_wm()
    sub.reset_transient()
    return {"seen_entities": len(SEEN_ENTITIES), "training_pairs": n_pairs, "op_attractors": sub.op_attr_count}
