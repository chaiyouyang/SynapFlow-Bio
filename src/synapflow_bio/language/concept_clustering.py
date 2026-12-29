"""Sem-2: Autonomous concept formation via distributional context signatures.

Evaluates whether entities sharing similar contexts (WITHOUT directly co-occurring!)
converge to closer internal SNN state representations than unrelated entities —
AND tests Codex's adversarial co-occurrence counterexamples (`like/eat` vs `fear`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from synapflow_bio.language.sequence_snn import MultiTimescaleSequenceSNN


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@torch.no_grad()
def extract_entity_context_signature(
    snn: MultiTimescaleSequenceSNN,
    entity: str,
    context_sentences: list[str],
) -> np.ndarray:
    """Average the SNN's downstream *predictive* readout vector right after reading `entity`
    across the raw sentences where `entity` appears.

    Purely reflects the neural network's learned distributional context expectation
    (zero category labels, zero entity-pair co-occurrence table!).
    """
    vecs: list[np.ndarray] = []
    old_frozen = snn.codec.frozen
    snn.codec.frozen = True
    try:
        for sent in context_sentences:
            pos = sent.find(entity)
            if pos < 0:
                continue
            prefix = sent[: pos + len(entity)]
            snn.reset_state()
            snn.step_char_propagate("<BOS>", allow_register=False)
            for ch in prefix:
                snn.step_char_propagate(ch, allow_register=False)
            # Combine downstream predicted context activity (what follows this entity!)
            sealed = snn.seal_prediction(min_score=0.0, min_margin=0.0)
            p_vec = sealed["pred_vec"].detach().cpu().numpy().copy()
            vecs.append(p_vec)
            snn.reset_state()
    finally:
        snn.codec.frozen = old_frozen
        snn.reset_state()

    if not vecs:
        return np.zeros(snn.n_in, dtype=np.float32)
    mean_v = np.mean(vecs, axis=0)
    n = float(np.linalg.norm(mean_v))
    return (mean_v / n).astype(np.float32) if n > 1e-8 else mean_v.astype(np.float32)


def evaluate_concept_clustering(
    snn: MultiTimescaleSequenceSNN,
    entity_groups: dict[str, list[str]],
    corpus_sentences: list[str],
    adversarial_pairs: list[tuple[str, str, str]],
) -> dict[str, Any]:
    """Measure within-category vs cross-category similarity & adversarial separation.

    `adversarial_pairs`: list of (anchor, same_category_peer, cooccurring_non_peer)
    e.g., anchor moves near peer (same category) rather than cooccurring prey/predator!
    """
    sigs: dict[str, np.ndarray] = {}
    ent_to_cat: dict[str, str] = {}
    for cat, ents in entity_groups.items():
        for e in ents:
            sigs[e] = extract_entity_context_signature(snn, e, corpus_sentences)
            ent_to_cat[e] = cat

    entities = list(sigs.keys())
    within_sims: list[float] = []
    cross_sims: list[float] = []
    nn_hits = 0
    for e1 in entities:
        best_sim = -2.0
        best_e = ""
        for e2 in entities:
            if e1 == e2:
                continue
            sim = _cosine(sigs[e1], sigs[e2])
            if ent_to_cat[e1] == ent_to_cat[e2]:
                within_sims.append(sim)
            else:
                cross_sims.append(sim)
            if sim > best_sim:
                best_sim = sim
                best_e = e2
        if best_e and ent_to_cat[best_e] == ent_to_cat[e1]:
            nn_hits += 1

    adv_results: list[dict[str, Any]] = []
    adv_pass = 0
    for anchor, peer, distractor in adversarial_pairs:
        s_a = extract_entity_context_signature(snn, anchor, corpus_sentences)
        s_p = extract_entity_context_signature(snn, peer, corpus_sentences)
        s_d = extract_entity_context_signature(snn, distractor, corpus_sentences)
        sim_peer = _cosine(s_a, s_p)
        sim_dist = _cosine(s_a, s_d)
        ok = sim_peer > sim_dist
        if ok:
            adv_pass += 1
        adv_results.append(
            {
                "anchor": anchor,
                "same_cat_peer": peer,
                "cooccurring_distractor": distractor,
                "sim_peer": round(sim_peer, 4),
                "sim_distractor": round(sim_dist, 4),
                "passed": ok,
            }
        )

    mean_within = float(np.mean(within_sims)) if within_sims else 0.0
    mean_cross = float(np.mean(cross_sims)) if cross_sims else 0.0
    return {
        "mean_within_sim": round(mean_within, 4),
        "mean_cross_sim": round(mean_cross, 4),
        "separation_margin": round(mean_within - mean_cross, 4),
        "nn_purity": round(nn_hits / max(1, len(entities)), 4),
        "nn_hits": nn_hits,
        "total_entities": len(entities),
        "adversarial_pass_rate": round(adv_pass / max(1, len(adversarial_pairs)), 4),
        "adversarial_details": adv_results,
    }
