#!/usr/bin/env python3
"""
Generate a seeded, grade-stratified 70/10/20 train/validation/test partition and write the
image lists (train.txt, val.txt, test.txt) plus a data.yaml.

  * Image-level split (default): used when no patient information exists.
  * Patient-level split (--groups groups.csv with columns image,group): all images of one
    patient (group) go to the same subset. Use this if the clinic can supply anonymous
    patient identifiers; then also pass the same file to evaluate dfu.py --groups-test.

--grades is a CSV (image,grade) with the Wagner grade of each image (1-4), used for stratification.
The partition actually used in the original experiments was generated in Roboflow; the lists of
images in each subset are published so that it can be verified. Use this script to repeat the
experiment at the patient level.
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grades", required=True, help="CSV with columns image,grade")
    ap.add_argument("--groups", help="CSV with columns image,group (patient identifier)")
    ap.add_argument("--images-dir", default="images")
    ap.add_argument("--out", default="split")
    ap.add_argument("--fractions", type=float, nargs=3, default=[0.7, 0.1, 0.2])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    grade = {r["image"]: r["grade"] for r in csv.DictReader(open(a.grades, newline=""))}
    group = {r["image"]: r["group"] for r in csv.DictReader(open(a.groups, newline=""))} if a.groups else {im: im for im in grade}
    members = defaultdict(list)
    for im in grade:
        members[group[im]].append(im)
    rng = random.Random(a.seed)
    units = list(members)
    rng.shuffle(units)
    units.sort(key=lambda u: -len(members[u]))  # place large groups first, ties stay shuffled
    names = ["train", "val", "test"]
    total = Counter(grade.values())
    target = {s: {g: total[g] * f for g in total} for s, f in zip(names, a.fractions)}
    have = {s: Counter() for s in names}
    assign = {s: [] for s in names}
    for u in units:
        comp = Counter(grade[im] for im in members[u])
        # give the unit to the subset whose relative remaining need is largest for this unit's grades
        best = max(names, key=lambda s: sum(comp[g] * (target[s][g] - have[s][g]) / max(target[s][g], 1e-9)
                                            for g in comp))
        assign[best] += members[u]
        have[best].update(comp)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in names:
        (out / f"{s}.txt").write_text("\n".join(f"{a.images_dir}/{im}" for im in sorted(assign[s])) + "\n")
    # leakage check
    sets = {s: {group[im] for im in assign[s]} for s in names}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]) or not a.groups
    (out / "data.yaml").write_text(
        f"path: .\ntrain: {out.name}/train.txt\nval: {out.name}/val.txt\ntest: {out.name}/test.txt\n"
        "names:\n  0: grade-1\n  1: grade-2\n  2: grade-3\n  3: grade-4\n")
    for s in names:
        print(s, len(assign[s]), dict(sorted(have[s].items())))


if __name__ == "__main__":
    main()
