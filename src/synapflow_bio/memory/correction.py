"""Pure neural-attribution correction via versioned mature-group deactivation.

NO input -> group lookup tables are allowed. When a prediction errors and picks
predicted_out != target_out, we inspect ONLY the active mature groups that
actually delivered spikes to predicted_out during that trial and deactivate the
highest-contributing group(s) via active_group_mask (never mutating weights).
"""

from __future__ import annotations

from synapflow_bio.core.types import TrialTrace
from synapflow_bio.synapses.graph import SynapseGraph


def deactivate_conflicting_groups(
    graph: SynapseGraph,
    trace: TrialTrace,
    wrong_out: int,
    target_out: int,
) -> list[str]:
    """Deactivate mature group(s) driving wrong_out during the prediction trace."""
    contributors: list[tuple[str, float]] = []
    for gid, out_map in trace.group_output_deliveries.items():
        if not graph.active_group_mask.get(gid, False):
            continue
        grp = graph.groups.get(gid)
        if grp is None or grp.target_out != wrong_out:
            continue
        contrib = float(out_map.get(wrong_out, 0.0))
        if contrib > 0.0:
            contributors.append((gid, contrib))

    if not contributors:
        return []

    # Sort descending by actual spike delivery contribution (deterministic tie-break)
    contributors.sort(key=lambda item: (-item[1], item[0]))

    # Deactivate contributing groups responsible for >= 50% of wrong_out drive (at least top 1)
    total_contrib = sum(c for _, c in contributors)
    deactivated: list[str] = []
    accum = 0.0
    for gid, contrib in contributors:
        graph.set_group_active(gid, False)
        deactivated.append(gid)
        accum += contrib
        if accum >= 0.65 * total_contrib:
            break
    return deactivated
