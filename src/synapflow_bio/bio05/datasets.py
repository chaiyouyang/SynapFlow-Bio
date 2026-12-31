"""English-only benchmarks for Bio 0.5.1: strictly orthogonal E2 + true counterfactual swaps (BIO-0059)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class E0Sample:
    name: str
    entity: str
    prompt: str
    group: str


@dataclass(frozen=True)
class OneShotScenario:
    scenario_id: int
    statements: tuple[tuple[str, str, str], ...]
    distractors: tuple[str, ...]
    query_prefix: str
    query_entity: str
    target_attr: str
    foil_attr: str
    first_bifurcation_idx: int
    pair_type: str
    # Explicit orthogonal factorial tags (BIO-0059 Fix #4)
    entity_type: str = "unseen_random"   # unseen_random | similar_entity
    attr_type: str = "distinct_first"    # distinct_first | confusable_prefix
    prefix_match: str = "same_prefix"    # same_prefix | cross_prefix
    n_distractors: int = 0               # 0 | 1 | 3 | 5
    query_order: int = 0                 # 0 (first stmt) | 1 (second stmt)
    swap_pair_id: int = -1               # shared id between base & counterfactual swap twin
    is_swap_twin: bool = False
    is_unknown_query: bool = False


@dataclass(frozen=True)
class CoexistenceSequence:
    sentences: tuple[tuple[str, str, str], ...]


def first_diff_index(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def build_e0_benchmark(seed: int = 201, n_random_pairs: int = 100) -> dict[str, list[E0Sample]]:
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
        return f"{cons[int(rng.integers(len(cons)))]}{vows[int(rng.integers(len(vows)))]}{cons[int(rng.integers(len(cons)))]}"

    seen: set[str] = set()
    random_samples: list[E0Sample] = []
    prefixes = ("A", "The", "My")
    for i in range(n_random_pairs):
        w = make_word()
        while w in seen:
            w = make_word()
        seen.add(w)
        p_q = prefixes[1 + int(rng.integers(2))]
        random_samples.append(E0Sample(f"rnd_{i}_enc", w, f"A {w} is ", "random_pair"))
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
    """Strictly orthogonal factorial design (BIO-0059 Fix #4).

    Factors crossed orthogonally (zero confounding between pair_type & prefix_match!):
      entity_type   in {unseen_random, similar_entity}   (2)
      attr_type     in {distinct_first, confusable_prefix} (2)
      prefix_match  in {same_prefix, cross_prefix}       (2)
      n_distractors in {0, 1, 3, 5}                      (4)
      query_order   in {0, 1}                            (2)
    Total cells = 64; cycling cleanly covers balanced n_scenarios (e.g., 200).
    """
    rng = np.random.default_rng(seed)
    cons = "bcdfghjklmnpqrstvwxz"
    vows = "aeiou"

    def make_nonce(length: int = 3) -> str:
        return "".join((cons if pos % 2 == 0 else vows)[int(rng.integers(len(cons if pos % 2 == 0 else vows)))] for pos in range(length))

    # Build explicit orthogonal factor grid
    grid: list[tuple[str, str, str, int, int]] = []
    for ent_t in ("unseen_random", "similar_entity"):
        for attr_t in ("distinct_first", "confusable_prefix"):
            for pref_m in ("same_prefix", "cross_prefix"):
                for n_dist in (0, 1, 3, 5):
                    for q_ord in (0, 1):
                        grid.append((ent_t, attr_t, pref_m, n_dist, q_ord))
    rng.shuffle(grid)

    scenarios: list[OneShotScenario] = []
    alt_prefixes = ("The", "My")
    for sid in range(n_scenarios):
        ent_t, attr_t, pref_m, n_dist, q_ord = grid[sid % len(grid)]
        e1 = make_nonce(3)
        if ent_t == "similar_entity":
            e2 = cons[(cons.index(e1[0]) + 1) % len(cons)] + e1[1:]
        else:
            e2 = make_nonce(3)
            while e2 == e1 or e2[0] == e1[0]:
                e2 = make_nonce(3)

        if attr_t == "confusable_prefix":
            a1, a2 = CONFUSABLE_PAIRS[int(rng.integers(len(CONFUSABLE_PAIRS)))]
        else:
            a1 = make_nonce(3)
            a2 = make_nonce(3)
            while a2[0] == a1[0]:
                a2 = make_nonce(3)

        q_pref = "A" if pref_m == "same_prefix" else alt_prefixes[int(rng.integers(2))]
        dists = tuple(str(DISTRACTOR_POOL[(sid + j) % len(DISTRACTOR_POOL)]) for j in range(n_dist))
        q_ent, t_attr, f_attr = (e1, a1, a2) if q_ord == 0 else (e2, a2, a1)
        pair_label = f"{ent_t}__{attr_t}__{pref_m}"

        scenarios.append(
            OneShotScenario(
                scenario_id=sid,
                statements=(("A", e1, a1), ("A", e2, a2)),
                distractors=dists,
                query_prefix=q_pref,
                query_entity=q_ent,
                target_attr=t_attr,
                foil_attr=f_attr,
                first_bifurcation_idx=first_diff_index(t_attr, f_attr),
                pair_type=pair_label,
                entity_type=ent_t,
                attr_type=attr_t,
                prefix_match=pref_m,
                n_distractors=n_dist,
                query_order=q_ord,
                swap_pair_id=sid,
                is_swap_twin=False,
            )
        )
    return scenarios


def build_e2_counterfactual_swap_pairs(scenarios: list[OneShotScenario]) -> list[tuple[OneShotScenario, OneShotScenario]]:
    """Construct TRUE paired counterfactual attribute-swap twins (BIO-0059 Fix #4).

    Base : (A e1 is a1. A e2 is a2.) -> query e_q expects target=a_q, foil=a_other
    Twin : (A e1 is a2. A e2 is a1.) -> SAME query e_q now expects target=a_other, foil=a_q!
    """
    pairs = []
    for sc in scenarios:
        (p1, e1, a1), (p2, e2, a2) = sc.statements
        twin = OneShotScenario(
            scenario_id=sc.scenario_id,
            statements=((p1, e1, a2), (p2, e2, a1)),
            distractors=sc.distractors,
            query_prefix=sc.query_prefix,
            query_entity=sc.query_entity,
            target_attr=sc.foil_attr,
            foil_attr=sc.target_attr,
            first_bifurcation_idx=sc.first_bifurcation_idx,
            pair_type=sc.pair_type,
            entity_type=sc.entity_type,
            attr_type=sc.attr_type,
            prefix_match=sc.prefix_match,
            n_distractors=sc.n_distractors,
            query_order=sc.query_order,
            swap_pair_id=sc.scenario_id,
            is_swap_twin=True,
        )
        pairs.append((sc, twin))
    return pairs


def build_codex_5sentence_sequence() -> CoexistenceSequence:
    return CoexistenceSequence(
        sentences=(
            ("A cat is red.", "initial", "recruit"),
            ("A cat is red.", "repeat", "reuse_dedup"),
            ("A cat is small.", "multi_attr", "coexist_recruit"),
            ("Actually, the cat is blue.", "correction", "coexist_recency_or_suppress"),
            ("Another cat is red.", "other_instance", "separate_instance"),
        )
    )
