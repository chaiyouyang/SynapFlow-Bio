"""Output spike competition decoder with explicit refusal criteria."""

from __future__ import annotations


def decode_output_counts(
    output_counts: list[int],
    min_output_spikes: int = 2,
    min_output_margin: int = 1,
) -> tuple[int | None, int, bool, str]:
    """Decode winner output ID from spike counts, or refuse on silence/tie/weak margin.

    Returns: (predicted_out_id | None, margin, refused, reason)
    """
    if not output_counts:
        return None, 0, True, "no_outputs"

    ranked = sorted(enumerate(output_counts), key=lambda kv: (-kv[1], kv[0]))
    top_id, top_count = ranked[0]
    second_count = ranked[1][1] if len(ranked) > 1 else 0
    margin = top_count - second_count

    if top_count <= 0:
        return None, 0, True, "silence"
    if top_count < min_output_spikes:
        return None, margin, True, "below_min_spikes"
    if margin == 0:
        return None, 0, True, "tie"
    if margin < min_output_margin:
        return None, margin, True, "insufficient_margin"
    return top_id, margin, False, "ok"
