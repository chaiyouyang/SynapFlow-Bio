"""SHA-256 fingerprint for verifying mature synapse numerical immutability."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable

from synapflow_bio.synapses.groups import SynapseEdge


def compute_mature_fingerprint(edges: Iterable[SynapseEdge]) -> str:
    """Deterministic SHA-256 over all mature frozen edges (both active and dormant)."""
    rows = sorted(
        (
            e.edge_id,
            e.src,
            e.dst,
            f"{e.weight:.12g}",
            e.delay,
            e.group_id,
        )
        for e in edges
    )
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
