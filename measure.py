"""Recompute paired contrasts and residual statistics. No GPU required."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def measure(folder):
    seeds = (20261214, 7359)
    results = []
    for seed in seeds:
        for case in ("normal", "skip21", "skip", "skip23", "random", "random2"):
            with Image.open(folder / f"{case}_{seed}.png") as im:
                x = np.asarray(im.convert("RGB"), dtype=np.float64)
            assert x.shape == (640, 512, 3)
            gray = x @ [0.2126, 0.7152, 0.0722]
            local = gray.reshape(40, 16, 32, 16).std(axis=(1, 3)).mean()
            if case == "normal":
                base, reference = local, x
            results.append([seed, case, local, 100 * (local / base - 1),
                            np.abs(x - reference).mean()])
    yield "contrast", ["seed","case","local_sd","relative_pct","rgb_mae"], results
    stats = []
    for case in ("normal", "random"):
        for seed in seeds:
            src = folder / f"probe_{case}_{seed}.json"
            trace = json.loads(src.read_text(encoding="utf-8"))
            for layer in range(20, 25):
                arr = np.asarray(trace[str(layer)]) * 100
                assert arr.shape == (20, 2) and np.isfinite(arr).all()
                stats.append([case, seed, layer, *arr.mean(axis=0)])
    yield "updates", ["case","seed","block","image_pct","text_pct"], stats


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"data"
    for name, header, rows in measure(path):
        out = path / (name + ".csv")
        with out.open("w", newline="", encoding="utf-8") as fp:
            csv.writer(fp).writerows([header] + rows)
        print(out)
        for row in rows:
            print(*(f"{v:.3f}" if isinstance(v,float) else v for v in row))
