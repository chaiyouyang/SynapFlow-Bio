"""Configurable continuous dual-GPU stability soak runner (3m / 30m / 2h / 8h / 24h)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synapflow_bio.bio03.config import Bio03Config
from synapflow_bio.bio03.kernel_gpu import Bio03Kernel
from synapflow_bio.bio03.minigrid_world import BioWorldMiniGrid, SceneObjectSpec
from synapflow_bio.bio03.sleep_consolidator import run_bio03_consolidation_cycle
from synapflow_bio.gpu.device import check_vram_and_temp_budget, query_gpu_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=3.0)
    parser.add_argument("--out-dir", default="/data/synapflow-bio/runs/soak")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "soak_telemetry.jsonl"
    end_ts = time.time() + args.minutes * 60.0

    k = Bio03Kernel(Bio03Config(device="cuda:0", n_e=512, n_i=128, ticks_per_frame=8, seed=2026))
    w = BioWorldMiniGrid(width=4, height=3, seed=2026, include_noisy_tv=True)
    w.reset_with_objects([SceneObjectSpec((1, 1), "red", "circle"), SceneObjectSpec((2, 2), "blue", "square")])
    actions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    cycle = 0
    nan_hits = 0

    with log_path.open("w", encoding="utf-8") as f:
        while time.time() < end_ts:
            cycle += 1
            ok0, r0 = check_vram_and_temp_budget(0)
            ok1, r1 = check_vram_and_temp_budget(1)
            if not (ok0 and ok1):
                print(f"SAFETY PAUSE at cycle {cycle}: {r0}, {r1}")
                break
            # Online sensory-motor steps on GPU 0
            last_mse = 0.0
            for step in range(20):
                obs_t = torch.from_numpy(w.observe_entangled_vector())
                obs_n, _ = w.action_move_agent(*actions[(cycle + step) % 4])
                res = k.step_sensory_frame_predict_dynamic(obs_t, (cycle + step) % 4, torch.from_numpy(obs_n), source="REAL_ENV")
                last_mse = res["dyn_mse"]
                if not np.isfinite_val(last_mse):
                    nan_hits += 1
            # Record episodic experience & consolidate on GPU 1
            v = torch.from_numpy(w.observe_entangled_vector()).to(k.device)
            v = v / (float(torch.linalg.norm(v).item()) + 1e-8)
            k.record_episodic(v, v, event_id=f"soak_{cycle}", source="REAL_ENV", is_critical=(cycle % 10 == 0))
            cons = run_bio03_consolidation_cycle(k, [(v, v)], device="cuda:1")
            row = {
                "cycle": cycle,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "dyn_mse": last_mse,
                "nan_hits": nan_hits,
                "rss_mib": round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 2),
                "consolidation": cons,
                "telemetry": k.telemetry(),
                "gpus": query_gpu_stats(),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            time.sleep(2.0)

    summary = {
        "target_minutes": args.minutes,
        "cycles_completed": cycle,
        "nan_hits": nan_hits,
        "final_telemetry": k.telemetry(),
        "final_gpus": query_gpu_stats(),
        "log_path": str(log_path),
    }
    (out_dir / "soak_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SOAK DONE: {cycle} cycles, nan_hits={nan_hits} -> {out_dir / 'soak_summary.json'}")


class np:  # tiny stdlib helper avoiding extra import overhead
    @staticmethod
    def isfinite_val(x: float) -> bool:
        import math
        return math.isfinite(x)


if __name__ == "__main__":
    main()
