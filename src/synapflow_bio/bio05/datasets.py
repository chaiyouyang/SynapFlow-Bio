"""English-only benchmarks for Bio 0.5 E0 (indexing), E1 (echo/recovery), and E2 (one-shot binding)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class E0Sample:
    name: str
    entity: str
    prompt: str
    group: str  # "same_cat" | "diff_dog" | "diff_bat" | "tier_q" | "random_pair"


@dataclass(frozen=True)
class OneShotScenario:
    scenario_id: int
    statements: tuple[tuple[str, str, str], ...]  # (prefix, entity, attr)
    distractors: tuple[str, ...]
    query_prefix: str
    query_entity: str
    target_attr: str
    foil_attr: str
    first_bifurcation_idx: int
    pair_type: str  # "unseen_random" | "confusable_prefix" | "similar_entity" | "swap"
    is_unknown_query: bool = False


@dataclass(frozen=True)
class CoexistenceSequence:
    sentences: tuple[tuple[str, str, str], ...]  # (text, role, expected_action)


def first_diff_index(a: str, b: str) -> int:
    """Index of first differing character between target and foil attribute."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def build_e0_benchmark(seed: int = 201, n_random_pairs: int = 100) -> dict[str, list[E0Sample]]:
    """Build E0 Tier-P (prefix variants + spelling neighbors + random unseen) and separate Tier-Q."""
    rng = np.random.default_rng(seed)
    canonical = [
        E0Sample("enc_cat", "cat", "A cat is ", "same_cat"),
        E0Sample("q_the_cat", "cat", "The cat is ", "same_cat"),
        E0Sample("q_my_cat", "cat", "My cat is ", "same_cat"),
        E0Sample("q_a_dog", "dog", "A dog is ", "diff_dog"),
        E0Sample("q_a_bat", "bat", "A bat is ", "diff_bat"),
        E0Sample("q_a_rat", "rat", "A rat is ", "diff_bat"),
    ]
    tier_q = [
        E0Sample("tier_q_color", "cat", "What color is the cat?", "tier_q"),
        E0Sample("tier_q_what", "cat", "What is the cat?", "tier_q"),
    ]
    cons = "bcdfghjklmnpqrstvwxz"
    vows = "aeiou"

    def make_word() -> str:
        c1 = cons[int(rng.integers(len(cons)))]
        v1 = vows[int(rng.integers(len(vows)))]
        c2 = cons[int(rng.integers(len(cons)))]
        return f"{c1}{v1}{c2}"

    seen: set[str] = set()
    random_samples: list[E0Sample] = []
    prefixes = ("A", "The", "My")
    for i in range(n_random_pairs):
        w = make_word()
        while w in seen:
            w = make_word()
        seen.add(w)
        p_enc = prefixes[0]
        p_q = prefixes[1 + int(rng.integers(2))]
        random_samples.append(E0Sample(f"rnd_{i}_enc", w, f"{p_enc} {w} is ", "random_pair"))
        random_samples.append(E0Sample(f"rnd_{i}_q", w, f"{p_q} {w} is ", "random_pair"))
    return {"tier_p": canonical, "tier_q": tier_q, "random_pairs": random_samples}


CONFUSABLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("red", "rose"),
    ("blue", "black"),
    ("green", "gray"),
    ("pink", "purple"),
    ("fep", "fom"),
    ("kal", "kix"),
)

DISTRACTOR_POOL: tuple[str, ...] = (
    "the wind blows softly.",
    "a river runs south.",
    "night falls quietly.",
    "birds cross the sky.",
    "leaves drift down.",
)


def build_e2_scenarios(seed: int = 201, n_scenarios: int = 200) -> list[OneShotScenario]:
    """Balanced 200-scenario one-shot binding benchmark (Spec §8 P0-6)."""
    rng = np.random.default_rng(seed)
    cons = "bcdfghjklmnpqrstvwxz"
    vows = "aeiou"

    def make_nonce(length: int = 3) -> str:
        out = []
        for pos in range(length):
            pool = cons if pos % 2 == 0 else vows
            out.append(pool[int(rng.integers(len(pool)))])
        return "".join(out)

    scenarios: list[OneShotScenario] = []
    prefixes = ("A", "The", "My")
    for sid in range(n_scenarios):
        bucket = sid % 4
        e1 = make_nonce(3)
        e2 = make_nonce(3)
        while e2 == e1:
            e2 = make_nonce(3)
        if bucket == 1:
            # Shared-prefix confusable attribute pairs (tests bifurcation, not just char 0!)
            a1, a2 = CONFUSABLE_PAIRS[int(rng.integers(len(CONFUSABLE_PAIRS)))]
            pair_type = "confusable_prefix"
        elif bucket == 2:
            # Similar-spelling entities (e.g., dax vs bax)
            e2 = cons[(cons.index(e1[0]) + 1) % len(cons)] + e1[1:]
            a1, a2 = make_nonce(3), make_nonce(3)
            while a2 == a1:
                a2 = make_nonce(3)
            pair_type = "similar_entity"
        else:
            a1, a2 = make_nonce(3), make_nonce(3)
            while a2 == a1:
                a2 = make_nonce(3)
            pair_type = "unseen_random" if bucket == 0 else "swap"

        # Balance order (query first vs second entity) and cross-prefix queries
        order_first = (sid // 4) % 2 == 0
        p1 = "A"
        p2 = "A"
        q_pref = prefixes[0] if (sid % 2 == 0) else prefixes[1 + int(rng.integers(2))]
        n_dist = (0, 1, 3, 5)[(sid // 8) % 4]
        dists = tuple(str(DISTRACTOR_POOL[(sid + j) % len(DISTRACTOR_POOL)]) for j in range(n_dist))
        if order_first:
            q_ent, t_attr, f_attr = e1, a1, a2
        else:
            q_ent, t_attr, f_attr = e2, a2, a1
        scenarios.append(
            OneShotScenario(
                scenario_id=sid,
                statements=((p1, e1, a1), (p2, e2, a2)),
                distractors=dists,
                query_prefix=q_pref,
                query_entity=q_ent,
                target_attr=t_attr,
                foil_attr=f_attr,
                first_bifurcation_idx=first_diff_index(t_attr, f_attr),
                pair_type=pair_type,
                is_unknown_query=False,
            )
        )
    return scenarios


def build_codex_5sentence_sequence() -> CoexistenceSequence:
    """Codex BIO-0055 / Spec §7.2 standard 5-sentence coexistence & correction sequence."""
    return CoexistenceSequence(
        sentences=(
            ("A cat is red.", "initial", "recruit"),
            ("A cat is red.", "repeat", "reuse_dedup"),
            ("A cat is small.", "multi_attr", "coexist_recruit"),
            ("Actually, the cat is blue.", "correction", "coexist_recency_or_suppress"),
            ("Another cat is red.", "other_instance", "separate_instance"),
        )
    )
