"""Recompute R3 metrics from the published outputs. Python standard library only."""
from pathlib import Path
from statistics import mean
import gzip
import json

ROOT = Path(__file__).resolve().parents[1] / "results/bio_0.5.6/R3"


def read(path):
    path = ROOT / path
    if path.exists():
        return json.loads(path.read_bytes())
    return json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes()))


def check(ok, context):
    if not ok:
        raise ValueError(context)


def main():
    table = read("aggregate.json")
    absolute = read("absolute/aggregate.json")
    check(len(table) == 11 and table.keys() == absolute.keys(), "test conditions")
    scores = {}
    for seed in ("541", "542", "543"):
        data = read(seed + "/raw.json")
        extra = read("absolute/" + seed + "/raw.json")
        streams = {read(f"{seed}/{arm}.json")["stream"] for arm in ("shared", "native", "bio")}
        streams.add(read(f"absolute/{seed}/absolute.json")["stream"])
        check(len(streams) == 1, seed + " task stream")
        for task in table:
            rows = data[task]["rows"]
            preds = dict(data[task]["preds"], absolute=extra[task])
            check(set(preds) == set(table[task]) | {"absolute"}, task)
            for arm, answers in preds.items():
                check(len(rows) == len(answers) == 1536, (seed, task, arm))
                hits = [a["text"][:3] == target for a, (_, target) in zip(answers, rows)]
                groups = [all(hits[i:i+4]) for i in range(0, len(hits), 4)]
                for metric, series in (("exact", hits), ("quartet", groups)):
                    scores.setdefault((task, arm, metric), []).append(mean(series))
    for (task, arm, metric), values in scores.items():
        saved = absolute[task] if arm == "absolute" else table[task][arm]
        check(abs(100 * mean(values) - saved[metric]) <= 0.000501, (task, arm, metric))
    print("Verified 11 conditions x 6 arms x 3 seeds. Values in percent.")
    print("condition        Bio   RoPE+S2   RoPE+attn   Abs+S2   Bio quartet")
    for task in table:
        row = [mean(scores[task, a, "exact"]) for a in ("bio", "shared", "native", "absolute")]
        row.append(mean(scores[task, "bio", "quartet"]))
        print(f"{task:12}", " ".join(f"{100*v:8.2f}" for v in row))


if __name__ == "__main__":
    main()
