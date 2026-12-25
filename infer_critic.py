"""Predict whether a proposed diagnosis is correct under the E6 feature contract."""
import argparse
import json
import math
from pathlib import Path


def sigmoid(value):
    e = math.exp(-abs(value))
    return 1 / (1 + e) if value >= 0 else e / (1 + e)


def score(weights, features):
    def stage(params, x):
        return sigmoid(params["bias"] + math.fsum(w * v for w, v in zip(params["weights"], x, strict=True)))
    names = weights["features"]
    if set(features) != set(names):
        raise ValueError("Expected exactly: " + ", ".join(names))
    x = [float(features[k]) for k in names]
    if not all(math.isfinite(v) for v in x):
        raise ValueError("All features must be finite")
    raw = stage(weights["critic"], x)
    return {"raw": raw, "calibrated": stage(weights["calibrator"], [raw])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--row", type=Path, help="One JSON object with the eight pre-decision features")
    parser.add_argument("--evaluate", type=Path, help="Labeled JSON Lines with a Boolean correct column")
    args = parser.parse_args()
    spec = json.loads(args.weights.read_bytes())
    if args.evaluate:
        errors = []
        with args.evaluate.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                y = row.pop("correct")
                if y not in (0, 1):
                    raise ValueError("Expected a binary target")
                errors.append((score(spec, row)["calibrated"] - y) ** 2)
        if not errors:
            parser.error("empty evaluation input")
        print(json.dumps({"n": len(errors), "brier": math.fsum(errors) / len(errors)}))
    else:
        x = json.loads(args.row.read_bytes()) if args.row else dict.fromkeys(spec["features"], 0)
        print(json.dumps({"features": x, **score(spec, x)}, allow_nan=False))


if __name__ == "__main__":
    main()
