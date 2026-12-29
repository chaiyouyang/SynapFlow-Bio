"""Atomic versioned snapshot persistence and rollback for BioNetwork."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    tmp_path.write_bytes(raw)
    os.replace(tmp_path, path)
    return len(raw)


def save_snapshot_file(path: str | Path, state: dict[str, Any]) -> dict[str, Any]:
    """Save full network state atomically with SHA-256 checksum."""
    out_path = Path(path)
    canonical = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    checksum = hashlib.sha256(canonical).hexdigest()
    wrapper = {
        "format": "synapflow-bio-snapshot-v1",
        "sha256": checksum,
        "state": state,
    }
    n_bytes = _atomic_write_json(out_path, wrapper)
    return {"path": str(out_path), "bytes": n_bytes, "sha256": checksum}


def load_snapshot_file(path: str | Path) -> dict[str, Any]:
    """Load and verify a saved snapshot JSON file."""
    in_path = Path(path)
    wrapper = json.loads(in_path.read_text(encoding="utf-8"))
    if wrapper.get("format") != "synapflow-bio-snapshot-v1":
        raise ValueError(f"Unsupported snapshot format: {wrapper.get('format')}")
    state = wrapper["state"]
    expected = wrapper["sha256"]
    canonical = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    actual = hashlib.sha256(canonical).hexdigest()
    if actual != expected:
        raise ValueError(f"Snapshot SHA-256 mismatch: expected {expected}, got {actual}")
    return state
