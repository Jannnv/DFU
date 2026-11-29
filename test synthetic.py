#!/usr/bin/env python3
"""Self-test of evaluate dfu.py on synthetic predictions (no images, no GPU)."""
import json, os, subprocess, sys, tempfile
import numpy as np

def make(path, n_img, seed):
    rng = np.random.default_rng(seed)
    imgs = []
    for i in range(n_img):
        ng = rng.integers(1, 4)
        gt, det = [], []
        for _ in range(ng):
            c = int(rng.choice(4, p=[.3, .4, .22, .08]))
            x1, y1 = rng.uniform(0, .6, 2); w, h = rng.uniform(.1, .4, 2)
            box = [x1, y1, min(x1 + w, 1), min(y1 + h, 1)]
            gt.append([c] + box)
            if rng.random() < 0.88:                      # detected
                j = rng.normal(0, .03, 4)
                dc = c if rng.random() < .82 else int(rng.integers(0, 4))
                det.append([*(np.clip(np.array(box) + j, 0, 1)), float(rng.beta(5, 2) if dc == c else rng.beta(2, 4)), dc])
            if rng.random() < 0.3:                       # duplicate lower-confidence box
                det.append([*(np.clip(np.array(box) + rng.normal(0, .05, 4), 0, 1)), float(rng.beta(2, 5)), c])
        for _ in range(rng.integers(0, 3)):              # false positives
            x1, y1 = rng.uniform(0, .7, 2); w, h = rng.uniform(.05, .3, 2)
            det.append([x1, y1, min(x1 + w, 1), min(y1 + h, 1), float(rng.beta(1.5, 5)), int(rng.integers(0, 4))])
        imgs.append({"image": f"img_{seed}_{i:04d}.jpg", "gt": gt, "det": det})
    json.dump({"images": imgs}, open(path, "w"))

if __name__ == "__main__":
    d = tempfile.mkdtemp()
    make(f"{d}/val.json", 190, 1); make(f"{d}/test.json", 370, 2)
    here = os.path.dirname(os.path.abspath(__file__))
    out = f"{d}/res"
    subprocess.run([sys.executable, f"{here}/evaluate dfu.py", "--val", f"{d}/val.json", "--test", f"{d}/test.json",
                    "--out", out, "--boot", "300", "--dpi", "150"], check=True, stdout=subprocess.DEVNULL)
    r = json.load(open(f"{out}/results.json"))
    M = np.array(r["test"]["confusion_matrix"])
    rows = r["test"]["rows"]
    for c in range(4):
        tp, fp, fn = M[c, c], M[c].sum() - M[c, c], M[:, c].sum() - M[c, c]
        assert abs(rows[c]["precision"] - tp / (tp + fp)) < 1e-12
        assert abs(rows[c]["recall"] - tp / (tp + fn)) < 1e-12
        assert abs(rows[c]["f1"] - 2 * tp / (2 * tp + fp + fn)) < 1e-12
        assert rows[c]["instances"] == M[:, c].sum()
        for k in ("precision", "recall", "f1", "map50"):
            assert rows[c][k + "_lo"] <= rows[c][k] + 1e-9 <= rows[c][k + "_hi"] + 2e-9, (c, k)
    assert abs(rows[4]["f1"] - np.mean([rows[c]["f1"] for c in range(4)])) < 1e-12
    for f in ("confusion matrix.pdf", "confusion matrix.tiff", "pr and f1 curves.pdf", "pr and f1 curves.eps",
              "metrics summary.csv", "metrics unrounded.csv"):
        assert os.path.exists(f"{out}/{f}"), f
    print("OK: confusion matrix identities, CI ordering and output files verified.")
    print("threshold", r["threshold_selection"]["threshold"])
    print(open(f"{out}/metrics summary.csv").read())
