#!/usr/bin/env python3
"""
Unified evaluation for the YOLOv11 diabetic-foot-ulcer (DFU) detector.

What this script does (one pass, one set of rules, so that the metric tables, the confusion
matrix and the curves all come from the SAME evaluation):

  1. Chooses the operating confidence threshold on the VALIDATION predictions only
     (threshold that maximises the macro-averaged F1-score over the Wagner grades).
  2. Applies that fixed threshold ONCE to the TEST predictions (no tuning on test).
  3. Computes per-class and macro precision, recall, F1, the confusion matrix and
     mAP@0.5 with one matching rule, so class-specific precision/recall/F1 can be
     reproduced exactly from the confusion matrix.
  4. Computes 95 % percentile-bootstrap confidence intervals by resampling test
     images (or patients, if a group file is supplied).
  5. Writes results.json, CSV tables and vector/TIFF figures (confusion matrix, PR and F1 curves).

Input: JSON files written by export-predictions.py (numpy + matplotlib + Pillow only
are needed here; no GPU, no ultralytics, no images).

Matching rule (identical for AP, P, R, F1 and the confusion matrix)
  * Detections are sorted by confidence. A detection is a true positive (TP) if it has
    the same class as a ground-truth box and IoU >= --iou (default 0.5). Each detection
    selects the ground-truth box with the highest IoU; each ground-truth box is claimed
    by the highest-confidence detection that selected it (one-to-one).
  * Unmatched detections that overlap (IoU >= --iou) an unmatched ground-truth box of a
    DIFFERENT class are counted as class confusions (predicted class, true class).
  * All remaining unmatched detections go to the background column (false detections);
    all remaining unmatched ground-truth boxes go to the background row (missed wounds).
  Consequently, for every class c:  TP = M[c,c];  FP = row sum - TP;  FN = column sum - TP.

Rows of the confusion matrix = predicted class, columns = true class (as in Ultralytics).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

CLASS_NAMES = ["Grade 1", "Grade 2", "Grade 3", "Grade 4"]


# --------------------------------------------------------------------------- I/O
def load_predictions(path):
    """Return list of dicts with sorted detections and ground truth (normalised xyxy)."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out = []
    for it in raw["images"]:
        gt = np.array(it["gt"], dtype=float).reshape(-1, 5)  # cls,x1,y1,x2,y2
        det = np.array(it["det"], dtype=float).reshape(-1, 6)  # x1,y1,x2,y2,conf,cls
        if len(det):
            det = det[np.argsort(-det[:, 4], kind="stable")]
        out.append({"image": it["image"], "gt": gt, "det": det})
    return out


def load_groups(path, images):
    """CSV with columns image,group -> integer group index per image (in `images` order)."""
    m = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m[row["image"]] = row["group"]
    missing = [im["image"] for im in images if im["image"] not in m]
    if missing:
        raise SystemExit(f"{len(missing)} images have no group id, e.g. {missing[:3]}")
    labels = sorted(set(m[im["image"]] for im in images))
    idx = {g: i for i, g in enumerate(labels)}
    return np.array([idx[m[im["image"]]] for im in images]), len(labels)


# ------------------------------------------------------------------ geometry/matching
def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def match(iou, allowed, thr):
    """One-to-one matching. iou: (n_det, n_gt), detections sorted by confidence (desc).
    Returns array det->gt index (-1 if unmatched)."""
    nd, ng = iou.shape
    out = -np.ones(nd, dtype=int)
    if nd == 0 or ng == 0:
        return out
    di, gi = np.nonzero(allowed & (iou >= thr))
    if di.size == 0:
        return out
    order = np.argsort(-iou[di, gi], kind="stable")
    di, gi = di[order], gi[order]
    _, first = np.unique(di, return_index=True)  # best-IoU gt for each detection
    di, gi = di[first], gi[first]  # now ordered by detection index (= by confidence)
    _, first = np.unique(gi, return_index=True)  # highest-confidence detection per gt
    di, gi = di[first], gi[first]
    out[di] = gi
    return out


def prepare(images, iou_thr):
    """Per-image TP flags for AP (all detections) and bookkeeping arrays."""
    img_id, conf, cls, tp = [], [], [], []
    gt_count = np.zeros((len(images), len(CLASS_NAMES)), dtype=int)
    for k, im in enumerate(images):
        gcls = im["gt"][:, 0].astype(int)
        for c in gcls:
            gt_count[k, c] += 1
        d = im["det"]
        if len(d) == 0:
            continue
        iou = box_iou(d[:, :4], im["gt"][:, 1:5])
        m = match(iou, d[:, 5].astype(int)[:, None] == gcls[None, :], iou_thr)
        img_id.append(np.full(len(d), k))
        conf.append(d[:, 4])
        cls.append(d[:, 5].astype(int))
        tp.append((m >= 0).astype(float))
    cat = (lambda L, dt: np.concatenate(L) if L else np.zeros(0, dtype=dt))
    conf_a, cls_a, tp_a, img_a = cat(conf, float), cat(cls, int), cat(tp, float), cat(img_id, int)
    order = np.argsort(-conf_a, kind="stable")
    return {"img": img_a[order], "conf": conf_a[order], "cls": cls_a[order],
            "tp": tp_a[order], "gt_count": gt_count, "n_images": len(images)}


def image_confusion(im, thr_conf, iou_thr, nc=len(CLASS_NAMES)):
    """(nc+1)x(nc+1) confusion matrix of one image at a confidence threshold."""
    M = np.zeros((nc + 1, nc + 1), dtype=int)  # rows predicted, cols true, index nc = background
    d = im["det"]
    d = d[d[:, 4] >= thr_conf] if len(d) else d
    gcls = im["gt"][:, 0].astype(int)
    gbox = im["gt"][:, 1:5]
    dcls = d[:, 5].astype(int) if len(d) else np.zeros(0, dtype=int)
    iou = box_iou(d[:, :4], gbox) if len(d) else np.zeros((0, len(gcls)))
    m = match(iou, dcls[:, None] == gcls[None, :], iou_thr)
    tp = m >= 0
    for c in dcls[tp]:
        M[c, c] += 1
    left_d = np.where(~tp)[0]
    left_g = np.array([j for j in range(len(gcls)) if j not in set(m[tp].tolist())], dtype=int)
    used_d, used_g = set(), set()
    if len(left_d) and len(left_g):
        sub = iou[np.ix_(left_d, left_g)]
        allowed = dcls[left_d][:, None] != gcls[left_g][None, :]
        m2 = match(sub, allowed, iou_thr)
        for a, b in enumerate(m2):
            if b >= 0:
                M[dcls[left_d[a]], gcls[left_g[b]]] += 1
                used_d.add(left_d[a])
                used_g.add(left_g[b])
    for a in left_d:
        if a not in used_d:
            M[dcls[a], nc] += 1
    for b in left_g:
        if b not in used_g:
            M[nc, gcls[b]] += 1
    return M


# --------------------------------------------------------------------------- metrics
def _trapz(y, x):
    return (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(y, x)


def average_precision(conf_sorted_tp, weights, n_gt):
    """101-point interpolated AP (COCO style) of one class. Inputs sorted by confidence."""
    keep = weights > 0
    tp, w = conf_sorted_tp[keep], weights[keep]
    if n_gt <= 0 or tp.size == 0:
        return 0.0, np.array([0.0, 1.0]), np.array([1.0, 0.0])
    tpc = np.cumsum(w * tp)
    fpc = np.cumsum(w * (1 - tp))
    recall = tpc / (n_gt + 1e-16)
    precision = tpc / (tpc + fpc)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x)), mrec, mpre


def f1_curves(prep, grid, weights=None):
    """Per-class P, R, F1 as functions of the confidence threshold (step function)."""
    nc = len(CLASS_NAMES)
    w = np.ones(len(prep["conf"])) if weights is None else weights[prep["img"]]
    n_gt = (prep["gt_count"] * (np.ones(prep["n_images"]) if weights is None else weights)[:, None]).sum(0)
    P = np.zeros((nc, len(grid)))
    R = np.zeros((nc, len(grid)))
    for c in range(nc):
        sel = prep["cls"] == c
        conf, tp, ww = prep["conf"][sel], prep["tp"][sel], w[sel]
        # conf sorted descending: number of detections with conf >= t
        asc = conf[::-1]
        idx = len(conf) - np.searchsorted(asc, grid, side="left")
        ctp = np.concatenate(([0.0], np.cumsum(ww * tp)))
        cdet = np.concatenate(([0.0], np.cumsum(ww)))
        tpc, npred = ctp[idx], cdet[idx]
        P[c] = np.where(npred > 0, tpc / np.maximum(npred, 1e-16), 1.0)
        R[c] = tpc / max(n_gt[c], 1e-16)
    F = 2 * P * R / (P + R + 1e-16)
    return P, R, F


def smooth(y, f):
    if f <= 0:
        return y
    nf = round(len(y) * f * 2) // 2 + 1
    pad = np.ones(nf // 2)
    yp = np.concatenate((pad * y[0], y, pad * y[-1]))
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def select_threshold(prep_val, smooth_f):
    grid = np.linspace(0, 1, 1001)
    _, _, F = f1_curves(prep_val, grid)
    macro = F.mean(0)
    sm = smooth(macro, smooth_f)
    t_s = float(grid[int(np.argmax(sm))])
    t_raw = float(grid[int(np.argmax(macro))])
    return {"threshold": t_s, "threshold_unsmoothed_argmax": t_raw, "smoothing_fraction": smooth_f,
            "macro_f1_at_threshold": float(macro[int(np.argmax(sm))]),
            "macro_f1_max_unsmoothed": float(macro.max())}, grid, F, macro


def metrics_from_confusion(M):
    nc = len(CLASS_NAMES)
    out = {}
    P, R, F = np.zeros(nc), np.zeros(nc), np.zeros(nc)
    for c in range(nc):
        tp = M[c, c]
        fp = M[c, :].sum() - tp
        fn = M[:, c].sum() - tp
        P[c] = tp / (tp + fp) if tp + fp > 0 else np.nan
        R[c] = tp / (tp + fn) if tp + fn > 0 else np.nan
        F[c] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else np.nan
        out[c] = {"TP": int(tp), "FP": int(fp), "FN": int(fn), "n_gt": int(tp + fn)}
    return P, R, F, out


def evaluate_split(prep, images, thr_conf, iou_thr, weights=None, per_image_cm=None):
    """Point estimates (weights=None) or one bootstrap replicate (image weights)."""
    nc = len(CLASS_NAMES)
    if per_image_cm is None:
        per_image_cm = np.stack([image_confusion(im, thr_conf, iou_thr) for im in images])
    k = np.ones(len(images)) if weights is None else weights
    M = np.tensordot(k, per_image_cm, axes=(0, 0))
    P, R, F, counts = metrics_from_confusion(M)
    w_det = k[prep["img"]]
    ap = np.zeros(nc)
    n_gt = (prep["gt_count"] * k[:, None]).sum(0)
    for c in range(nc):
        sel = prep["cls"] == c
        ap[c] = average_precision(prep["tp"][sel], w_det[sel], n_gt[c])[0]
    return {"M": M, "P": P, "R": R, "F1": F, "AP50": ap, "counts": counts}, per_image_cm


def bootstrap(prep, images, thr_conf, iou_thr, n_boot, seed, groups=None, n_groups=None):
    rng = np.random.default_rng(seed)
    n = len(images)
    cm = np.stack([image_confusion(im, thr_conf, iou_thr) for im in images])
    reps = {"P": [], "R": [], "F1": [], "AP50": []}
    for _ in range(n_boot):
        if groups is None:
            k = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        else:
            kg = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
            k = kg[groups].astype(float)
        res, _ = evaluate_split(prep, images, thr_conf, iou_thr, weights=k, per_image_cm=cm)
        for key in reps:
            v = res[key]
            reps[key].append(np.append(v, np.nanmean(v)))  # 4 classes + macro
    return {k: np.array(v) for k, v in reps.items()}


def ci(arr, level=95):
    lo, hi = np.nanpercentile(arr, [(100 - level) / 2, 100 - (100 - level) / 2], axis=0)
    return lo, hi


# --------------------------------------------------------------------------- output
def fmt(x, nd=3):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def save_figure(fig, base, dpi):
    import matplotlib.pyplot as plt
    from PIL import Image
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".eps", bbox_inches="tight")
    png = base + "-tmp.png"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    Image.open(png).convert("RGB").save(base + ".tiff", dpi=(dpi, dpi), compression="tiff_lzw")
    os.remove(png)
    plt.close(fig)


def figure_confusion(M, path_base, thr, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
                                "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    labels = [n for n in CLASS_NAMES] + ["Background"]
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(M, cmap="Blues", vmin=0)
    ax.set_xticks(range(5)); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("True class (ground truth)", fontsize=9)
    ax.set_ylabel("Predicted class", fontsize=9)
    top = M.max()
    for i in range(5):
        for j in range(5):
            if i == 4 and j == 4:
                continue
            ax.text(j, i, str(int(M[i, j])), ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.6 * top else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Number of wound instances", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    save_figure(fig, path_base, dpi)


def figure_curves(test_prep, val_curves, test_curves, thr, ap_test, path_base, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
                                "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    ax = axes[0]
    n_gt = test_prep["gt_count"].sum(0)
    py_all = []
    xs = np.linspace(0, 1, 1001)
    for c, name in enumerate(CLASS_NAMES):
        sel = test_prep["cls"] == c
        ap, mrec, mpre = average_precision(test_prep["tp"][sel], np.ones(sel.sum()), n_gt[c])
        py = np.interp(xs, mrec, mpre)
        py_all.append(py)
        ax.plot(xs, py, color=colors[c], lw=1.0, label=f"{name} {ap:.3f}")
    ax.plot(xs, np.mean(py_all, 0), color="black", lw=2.0, label=f"All classes {np.mean(ap_test):.3f} mAP@0.5")
    ax.set_xlabel("Recall", fontsize=8); ax.set_ylabel("Precision", fontsize=8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.legend(fontsize=5.5, loc="lower left")
    ax.set_title("(a) Test: precision-recall", fontsize=8)
    for ax, (grid, F), title in ((axes[1], val_curves, "(b) Validation: F1-confidence"),
                                 (axes[2], test_curves, "(c) Test: F1-confidence")):
        for c, name in enumerate(CLASS_NAMES):
            ax.plot(grid, F[c], color=colors[c], lw=1.0, label=name)
        ax.plot(grid, F.mean(0), color="black", lw=2.0, label="All classes")
        ax.axvline(thr, color="gray", ls="--", lw=1.0)
        ax.text(min(thr + 0.02, 0.62), 0.05, f"threshold = {thr:.3f}", fontsize=6.5)
        ax.set_xlabel("Confidence threshold", fontsize=8); ax.set_ylabel("F1-score", fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
        ax.set_title(title, fontsize=8)
    axes[1].legend(fontsize=5.5, loc="lower left")
    for a in axes:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    save_figure(fig, path_base, dpi)


# ----------------------------------------------------------------------------- main
def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--val", help="validation predictions JSON (from export-predictions.py)")
    ap_.add_argument("--test", required=True, help="test predictions JSON")
    ap_.add_argument("--out", default="results")
    ap_.add_argument("--threshold", type=float, help="use this confidence threshold instead of selecting one "
                     "(only for reproducing a threshold fixed in advance; do NOT tune it on the test set)")
    ap_.add_argument("--iou", type=float, default=0.5)
    ap_.add_argument("--smooth", type=float, default=0.1, help="moving-average fraction for the macro-F1 curve (0 = none)")
    ap_.add_argument("--boot", type=int, default=2000)
    ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--groups-test", help="CSV (image,group): resample patients instead of images")
    ap_.add_argument("--dpi", type=int, default=600)
    ap_.add_argument("--no-figures", action="store_true")
    a = ap_.parse_args()
    os.makedirs(a.out, exist_ok=True)

    test = load_predictions(a.test)
    prep_test = prepare(test, a.iou)
    result = {"settings": vars(a)}

    # ---- 1. threshold from the validation split only
    val_curves = None
    if a.val and a.threshold is None:
        val = load_predictions(a.val)
        prep_val = prepare(val, a.iou)
        sel, grid, F_val, macro_val = select_threshold(prep_val, a.smooth)
        thr = sel["threshold"]
        result["threshold_selection"] = dict(sel, split="validation", n_images=len(val))
        val_curves = (grid, F_val)
        print(f"Validation-selected threshold: {thr:.3f} (macro F1 {sel['macro_f1_at_threshold']:.3f})")
    elif a.threshold is not None:
        thr = a.threshold
        result["threshold_selection"] = {"threshold": thr, "split": "fixed by user"}
        print(f"Using user-fixed threshold {thr:.3f}")
    else:
        raise SystemExit("Provide --val (to select the threshold) or --threshold.")

    # ---- 2. test evaluation at the fixed threshold
    res, per_image_cm = evaluate_split(prep_test, test, thr, a.iou)
    M = res["M"].astype(int)
    P, R, F, counts = res["P"], res["R"], res["F1"], res["counts"]
    AP = res["AP50"]
    macro = {"precision": float(np.nanmean(P)), "recall": float(np.nanmean(R)),
             "f1": float(np.nanmean(F)), "map50": float(np.mean(AP))}

    # ---- 3. bootstrap
    groups, n_groups = (None, None)
    if a.groups_test:
        groups, n_groups = load_groups(a.groups_test, test)
    boot = bootstrap(prep_test, test, thr, a.iou, a.boot, a.seed, groups, n_groups)
    lo = {k: ci(v)[0] for k, v in boot.items()}
    hi = {k: ci(v)[1] for k, v in boot.items()}

    rows = []
    for c, name in enumerate(CLASS_NAMES):
        rows.append({"class": name, "instances": counts[c]["n_gt"], "TP": counts[c]["TP"], "FP": counts[c]["FP"],
                     "FN": counts[c]["FN"], "precision": P[c], "recall": R[c], "f1": F[c], "map50": AP[c],
                     "precision_lo": lo["P"][c], "precision_hi": hi["P"][c], "recall_lo": lo["R"][c],
                     "recall_hi": hi["R"][c], "f1_lo": lo["F1"][c], "f1_hi": hi["F1"][c],
                     "map50_lo": lo["AP50"][c], "map50_hi": hi["AP50"][c]})
    rows.append({"class": "All classes (macro)", "instances": int(sum(counts[c]["n_gt"] for c in range(4))),
                 "TP": sum(counts[c]["TP"] for c in range(4)), "FP": sum(counts[c]["FP"] for c in range(4)),
                 "FN": sum(counts[c]["FN"] for c in range(4)), "precision": macro["precision"],
                 "recall": macro["recall"], "f1": macro["f1"], "map50": macro["map50"],
                 "precision_lo": lo["P"][4], "precision_hi": hi["P"][4], "recall_lo": lo["R"][4],
                 "recall_hi": hi["R"][4], "f1_lo": lo["F1"][4], "f1_hi": hi["F1"][4],
                 "map50_lo": lo["AP50"][4], "map50_hi": hi["AP50"][4]})

    result["test"] = {"n_images": len(test), "threshold": thr, "iou": a.iou, "confusion_matrix": M.tolist(),
                      "rows": [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows],
                      "bootstrap": {"replicates": a.boot, "seed": a.seed,
                                    "unit": "patient" if groups is not None else "image",
                                    "level": 0.95, "method": "percentile"}}

    # ---- 4. tables
    with open(os.path.join(a.out, "metrics-unrounded.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(rows[0].keys()))
        for r in rows:
            w.writerow([repr(float(v)) if isinstance(v, (float, np.floating)) else v for v in r.values()])
    with open(os.path.join(a.out, "metrics-summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Class", "Instances", "Precision (95% CI)", "Recall (95% CI)", "F1-score (95% CI)", "mAP@0.5 (95% CI)"])
        for r in rows:
            cell = lambda k: f"{fmt(r[k])} ({fmt(r[k + '_lo'])}–{fmt(r[k + '_hi'])})"
            w.writerow([r["class"], r["instances"], cell("precision"), cell("recall"), cell("f1"), cell("map50")])
    with open(os.path.join(a.out, "confusion-matrix-test.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["predicted \\ true"] + CLASS_NAMES + ["Background"])
        for i, name in enumerate(CLASS_NAMES + ["Background"]):
            w.writerow([name] + [int(x) for x in M[i]])

    # ---- 5. figures
    if not a.no_figures:
        grid = np.linspace(0, 1, 1001)
        _, _, F_test = f1_curves(prep_test, grid)
        if val_curves is None:
            val_curves = (grid, F_test)  # no validation file given: panel (b) would be wrong, so say so
            print("WARNING: no --val given; panel (b) of the curve figure shows the TEST curve. Do not use it.", file=sys.stderr)
        figure_confusion(M, os.path.join(a.out, "confusion-matrix"), thr, a.dpi)
        figure_curves(prep_test, val_curves, (grid, F_test), thr, AP, os.path.join(a.out, "pr-and-f1-curves"), a.dpi)

    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"threshold": thr, "macro": macro}, indent=2))
    print("Confusion matrix (rows predicted, cols true; last = background):")
    print(M)


if __name__ == "__main__":
    main()
