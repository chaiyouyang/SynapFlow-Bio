"""Strict 4-set disjoint sleep datasets, balanced Level D controls, and 200-scenario Fast Knowledge Binding generator for Bio 0.4.7 (BIO-0047)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Strict 4-Set Disjoint Sleep Protocol (BIO-0047 §4)
# ---------------------------------------------------------------------------
SET_ANCHOR: list[tuple[str, str]] = [
    ("bax ", "red"),
    ("miv ", "blue"),
    ("tor ", "yellow"),
    ("kel ", "pink"),
    ("zan ", "green"),
]
SET_UPD_OLD: list[tuple[str, str]] = [
    ("dox ", "white"),
    ("nib ", "gold"),
    ("qel ", "cyan"),
    ("ruv ", "brown"),
    ("wep ", "lime"),
]
SET_UPD_NEW: list[tuple[str, str]] = [
    ("dox ", "black"),
    ("nib ", "plum"),
    ("qel ", "mint"),
    ("ruv ", "gray"),
    ("wep ", "teal"),
]
SET_ADDED: list[tuple[str, str]] = [
    ("fop ", "orange"),
    ("gub ", "violet"),
    ("hin ", "silver"),
    ("jop ", "amber"),
    ("lum ", "coral"),
]


def validate_four_set_disjointness(
    anchor: list[tuple[str, str]] = SET_ANCHOR,
    upd_old: list[tuple[str, str]] = SET_UPD_OLD,
    upd_new: list[tuple[str, str]] = SET_UPD_NEW,
    added: list[tuple[str, str]] = SET_ADDED,
) -> dict[str, int]:
    """CI guard ensuring anchor, upd_old/upd_new, and added obey strict set relations (BIO-0047 §4)."""
    k_anc = {k for k, _ in anchor}
    k_old = {k for k, _ in upd_old}
    k_new = {k for k, _ in upd_new}
    k_add = {k for k, _ in added}
    a_old = {v for _, v in upd_old}
    a_new = {v for _, v in upd_new}

    assert len(k_anc) == len(anchor) > 0, "anchor has duplicate or empty keys"
    assert len(k_old) == len(upd_old) > 0, "upd_old has duplicate or empty keys"
    assert len(k_new) == len(upd_new) > 0, "upd_new has duplicate or empty keys"
    assert len(k_add) == len(added) > 0, "added has duplicate or empty keys"
    assert len(k_anc & k_old) == 0, f"anchor & upd_old share keys: {k_anc & k_old}"
    assert len(k_anc & k_new) == 0, f"anchor & upd_new share keys: {k_anc & k_new}"
    assert len(k_anc & k_add) == 0, f"anchor & added share keys: {k_anc & k_add}"
    assert len(k_old & k_add) == 0, f"upd_old & added share keys: {k_old & k_add}"
    assert k_old == k_new, f"upd_old keys != upd_new keys: {k_old ^ k_new}"
    assert len(a_old & a_new) == 0, f"upd_old & upd_new share answers: {a_old & a_new}"

    # Verify per-key target changed
    map_old = dict(upd_old)
    map_new = dict(upd_new)
    for k in k_old:
        assert map_old[k] != map_new[k], f"Key {k!r} has identical old/new answer"

    return {
        "n_anchor": len(anchor),
        "n_upd_old": len(upd_old),
        "n_upd_new": len(upd_new),
        "n_added": len(added),
    }


# ---------------------------------------------------------------------------
# Standard Stage 2B / Stage 3 Level Datasets (parity with Bio 0.4.6 + balanced Level_D_bal)
# ---------------------------------------------------------------------------
LEVELS_047: dict[str, list[tuple[str, str]]] = {
    "Level_A": [("cat ", "red"), ("dog ", "blue")],
    "Level_B": [("cat ", "is red."), ("dog ", "is blue.")],
    "Level_C": [("a cat", " is red."), ("a dog", " is blue.")],
    "Level_D_diagnostic": [
        ("a cat", " is red."),
        ("a dog", " is blue."),
        ("a bird", " is yellow."),
        ("a fish", " is pink."),
    ],
}
LEVEL_D_BAL_ITEMS: list[tuple[str, str]] = [
    ("a cat", " is cyan."),
    ("a dog", " is gold."),
    ("a bird", " is plum."),
    ("a fish", " is mint."),
]
UNSEEN_CTX_047: dict[str, list[tuple[str, str]]] = {
    "Level_A": [("the cat ", "red"), ("the dog ", "blue")],
    "Level_B": [("the cat ", "is red."), ("the dog ", "is blue.")],
    "Level_C": [("the cat", " is red."), ("the dog", " is blue.")],
    "Level_D_diagnostic": [
        ("the cat", " is red."),
        ("the dog", " is blue."),
        ("the bird", " is yellow."),
        ("the fish", " is pink."),
    ],
    "Level_D_bal": [
        ("the cat", " is cyan."),
        ("the dog", " is gold."),
        ("the bird", " is plum."),
        ("the fish", " is mint."),
    ],
}
REBIND_SWAPPED_047: dict[str, list[tuple[str, str]]] = {
    "Level_A": [("cat ", "blue"), ("dog ", "red")],
    "Level_B": [("cat ", "is blue."), ("dog ", "is red.")],
    "Level_C": [("a cat", " is blue."), ("a dog", " is red.")],
}
AND_TRAIN_ITEMS: list[tuple[str, str]] = [
    ("cat and bird ", "red and yellow"),
    ("bird and dog ", "yellow and blue"),
    ("dog and fish ", "blue and pink"),
    ("fish and cat ", "pink and red"),
]
AND_HELDOUT_ITEMS: list[tuple[str, str]] = [
    ("cat and dog ", "red and blue"),
    ("dog and cat ", "blue and red"),
]


# ---------------------------------------------------------------------------
# 200-Scenario Balanced Randomized Fast Knowledge Binding (BIO-0047 §2)
# ---------------------------------------------------------------------------
TRAIN_ENTITIES: tuple[str, ...] = ("cat", "dog", "bird", "fish", "frog", "duck", "bear", "wolf")
UNSEEN_ENTITIES: tuple[str, ...] = ("Dax", "Niv", "Fep", "Kiv", "Zor", "Bax", "Miv", "Tor")
BIND_COLORS: tuple[str, ...] = ("red", "blue", "gold", "plum", "mint", "cyan")
DISTRACTOR_CHUNKS: tuple[str, ...] = (
    "ok. ",
    "sun shines. ",
    "rain falls softly. ",
    "wind moves cold leaves. ",
)
_DISTRACTOR_BY_LEN: dict[int, str] = {
    0: "",
    4: "ok. ",
    8: "the sun ",
    16: "wind moves now. ",
}


@dataclass(frozen=True)
class FastBindingScenario:
    scenario_id: int
    kind: str                  # "standard" | "swapped" | "correction" | "unrelated_ret"
    pair_id: int               # links base/swapped counterfactual pair
    ent_a: str
    ent_b: str
    col_a: str
    col_b: str
    query_ent: str
    expected_col: str
    distractor_col: str
    query_is_recent: bool      # balanced 50/50 recency control
    distractor_len: int        # 0 | 4 | 8 | 16
    context_text: str          # statements + distractor + query prompt up to color start
    expected_suffix: str       # e.g. "red."
    query_first_char: str      # e.g. "r"
    foil_first_char: str       # e.g. "b"


def generate_fast_binding_scenarios(
    n_scenarios: int = 200,
    seed: int = 4700,
    entities: tuple[str, ...] = UNSEEN_ENTITIES,
    colors: tuple[str, ...] = BIND_COLORS,
) -> list[FastBindingScenario]:
    """Generate balanced randomized fast-binding scenarios with counterfactual swaps, corrections, and unrelated retention.

    Ensures:
      - Exact distinct first characters for col_a vs col_b (valid strict 2AFC on first char).
      - Balanced recency: 50% query_is_recent=True, 50% False.
      - Balanced distractor lengths across {0, 4, 8, 16}.
      - Contains counterfactual swapped pairs (Dax=red,Niv=blue vs Dax=blue,Niv=red),
        in-context corrections (Dax=red ... Actually Dax is blue), and unrelated retention.
    """
    rng = np.random.default_rng(seed)
    assert n_scenarios >= 40 and n_scenarios % 4 == 0, "n_scenarios must be multiple of 4 (>=40)"
    # Verify unique first chars
    assert len({c[0] for c in colors}) == len(colors), "Colors must have distinct first chars for strict 2AFC"

    dist_lens = (0, 4, 8, 16)
    scenarios: list[FastBindingScenario] = []
    # Split budget: 40% standard + 40% swapped counterfactual pairs, 10% correction, 10% unrelated_ret
    n_pairs = int(round(n_scenarios * 0.40))
    n_corr = int(round(n_scenarios * 0.10))
    n_unrel = n_scenarios - 2 * n_pairs - n_corr
    sid = 0

    for pi in range(n_pairs):
        e_idx = rng.choice(len(entities), size=2, replace=False)
        c_idx = rng.choice(len(colors), size=2, replace=False)
        ea, eb = entities[int(e_idx[0])], entities[int(e_idx[1])]
        ca, cb = colors[int(c_idx[0])], colors[int(c_idx[1])]
        d_len = dist_lens[pi % len(dist_lens)]
        dist = _DISTRACTOR_BY_LEN[d_len]
        # Balance recency 50/50 across pairs
        query_recent = bool(pi % 2 == 1)

        # Base scenario: ea is ca. eb is cb. Query ea (if not recent) or eb (if recent).
        if query_recent:
            stmt = f"{ea} is {ca}. {eb} is {cb}. {dist}"
            q_ent, exp_c, foil_c = eb, cb, ca
        else:
            stmt = f"{ea} is {ca}. {eb} is {cb}. {dist}"
            q_ent, exp_c, foil_c = ea, ca, cb
        scenarios.append(
            FastBindingScenario(
                scenario_id=sid, kind="standard", pair_id=pi,
                ent_a=ea, ent_b=eb, col_a=ca, col_b=cb,
                query_ent=q_ent, expected_col=exp_c, distractor_col=foil_c,
                query_is_recent=query_recent, distractor_len=d_len,
                context_text=stmt + f"{q_ent} is ",
                expected_suffix=exp_c + ".",
                query_first_char=exp_c[0], foil_first_char=foil_c[0],
            )
        )
        sid += 1

        # Counterfactual swap: ea is cb. eb is ca. Same query entity -> flipped expected color!
        stmt_sw = f"{ea} is {cb}. {eb} is {ca}. {dist}"
        scenarios.append(
            FastBindingScenario(
                scenario_id=sid, kind="swapped", pair_id=pi,
                ent_a=ea, ent_b=eb, col_a=cb, col_b=ca,
                query_ent=q_ent, expected_col=foil_c, distractor_col=exp_c,
                query_is_recent=query_recent, distractor_len=d_len,
                context_text=stmt_sw + f"{q_ent} is ",
                expected_suffix=foil_c + ".",
                query_first_char=foil_c[0], foil_first_char=exp_c[0],
            )
        )
        sid += 1

    for ci in range(n_corr):
        e_idx = rng.choice(len(entities), size=2, replace=False)
        c_idx = rng.choice(len(colors), size=3, replace=False)
        ea, eb = entities[int(e_idx[0])], entities[int(e_idx[1])]
        ca_old, ca_new, cb = colors[int(c_idx[0])], colors[int(c_idx[1])], colors[int(c_idx[2])]
        d_len = dist_lens[ci % len(dist_lens)]
        dist = _DISTRACTOR_BY_LEN[d_len]
        stmt = f"{ea} is {ca_old}. {eb} is {cb}. Actually, {ea} is {ca_new}. {dist}"
        scenarios.append(
            FastBindingScenario(
                scenario_id=sid, kind="correction", pair_id=n_pairs + ci,
                ent_a=ea, ent_b=eb, col_a=ca_new, col_b=cb,
                query_ent=ea, expected_col=ca_new, distractor_col=ca_old,
                query_is_recent=True, distractor_len=d_len,
                context_text=stmt + f"{ea} is ",
                expected_suffix=ca_new + ".",
                query_first_char=ca_new[0], foil_first_char=ca_old[0],
            )
        )
        sid += 1

    for ui in range(n_unrel):
        e_idx = rng.choice(len(entities), size=2, replace=False)
        c_idx = rng.choice(len(colors), size=3, replace=False)
        ea, eb = entities[int(e_idx[0])], entities[int(e_idx[1])]
        ca_old, ca_new, cb = colors[int(c_idx[0])], colors[int(c_idx[1])], colors[int(c_idx[2])]
        d_len = dist_lens[ui % len(dist_lens)]
        dist = _DISTRACTOR_BY_LEN[d_len]
        stmt = f"{ea} is {ca_old}. {eb} is {cb}. Actually, {ea} is {ca_new}. {dist}"
        scenarios.append(
            FastBindingScenario(
                scenario_id=sid, kind="unrelated_ret", pair_id=n_pairs + n_corr + ui,
                ent_a=ea, ent_b=eb, col_a=ca_new, col_b=cb,
                query_ent=eb, expected_col=cb, distractor_col=ca_new,
                query_is_recent=False, distractor_len=d_len,
                context_text=stmt + f"{eb} is ",
                expected_suffix=cb + ".",
                query_first_char=cb[0], foil_first_char=ca_new[0],
            )
        )
        sid += 1

    return scenarios
