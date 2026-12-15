"""Collect complete SAFE-Merge Table 1 runs. All displayed values are percentages."""
import json
import statistics as stats
import sys
from pathlib import Path

import yaml

SUITES = {"TA8": 8, "TALL14": 14, "TALL20": 20}
PROBES = {"imagenet", "imagenet_r", "objectnet"}


def scores(path):
    data = json.loads(path.read_text())
    values = {k: float(v["accuracy"]) for k, v in data.items()
              if k not in ("average", "model_info")}
    if not all(0 <= x <= 1 for x in values.values()):
        raise ValueError(f"Invalid accuracy in {path}")
    return values


def metrics(folder, suite):
    cfg = Path(__file__).parent / "config/taskpool/CLIPVisionModelTaskPool"
    tasks = yaml.safe_load((cfg / f"clip-vit-classification_{suite}.yaml").read_text())
    expected = set(tasks["defaults"][-1]["/dataset/image_classification/test@test_datasets"])
    first = {}
    for step in range(SUITES[suite]):
        final = scores(folder / f"report_{step}.json")
        new = final.keys() - first.keys()
        if len(new) != 1 or len(final) != step + 1 or not final.keys() <= expected:
            raise ValueError(f"Invalid task sequence at step {step}")
        last = new.pop()
        first[last] = final[last]
    post = scores(folder / "report_post.json")
    if post.keys() != PROBES or final.keys() != expected:
        raise ValueError("Missing tasks or probes")
    acc = stats.mean(final.values())
    gen = stats.mean(post.values())
    h = 2 * acc * gen / (acc + gen) if acc + gen else 0
    bwt = stats.mean(final[k] - first[k] for k in first if k != last)
    return tuple(100 * x for x in (acc, gen, h, bwt))


def summary(root):
    print("Suite   orders    ACC         Gen.        H-score     BWT")
    for suite in SUITES:
        rows = []
        for seed in range(42, 52):
            folder = root / suite / f"version_{seed}"
            if not folder.exists():
                continue
            try:
                rows.append(metrics(folder, suite))
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                print(f"Skipping {folder}: {exc}", file=sys.stderr)
        cells = [f"{stats.mean(col):5.1f}±{stats.pstdev(col):.1f}" for col in zip(*rows)]
        print(f"{suite:7} {len(rows):2}/10     " + "   ".join(cells))


if __name__ == "__main__":
    if sys.argv[1] == "--complete":
        metrics(Path(sys.argv[2]), sys.argv[3])
    else:
        summary(Path(sys.argv[1]))
