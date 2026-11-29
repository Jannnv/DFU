#!/usr/bin/env python3
"""
Run a trained YOLO11 checkpoint on one data split and save predictions + ground truth
as JSON for evaluate dfu.py.

Run this once for the validation split and once for the test split with the SAME settings
(conf floor 0.001, NMS IoU 0.7, max 300 detections, 640 px, as in Ultralytics validation).
Coordinates are saved as normalised xyxy; IoU is invariant to per-axis scaling, so image
sizes are not needed.

Roboflow YOLO exports use the folder names train/, valid/ (validation) and test/.

Example
  python "export predictions.py" --weights runs/detect/train/weights/best.pt \
      --images dataset/valid/images --labels dataset/valid/labels --out "validation predictions.json" --hash-names
  python "export predictions.py" --weights runs/detect/train/weights/best.pt \
      --images dataset/test/images  --labels dataset/test/labels  --out "test predictions.json" --hash-names
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_labels(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c = int(float(v[0]))
            vals = np.array(v[1:], dtype=float)
            if len(vals) == 4:  # cx cy w h
                cx, cy, w, h = vals
                rows.append([c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            else:  # polygon -> enclosing box
                xs, ys = vals[0::2], vals[1::2]
                rows.append([c, xs.min(), ys.min(), xs.max(), ys.max()])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--hash-names", action="store_true",
                    help="replace file names by a salted hash so the JSON is non-identifiable and shareable")
    ap.add_argument("--salt", default="dfu-yolo11")
    a = ap.parse_args()

    from ultralytics import YOLO  # imported late so --help works without ultralytics
    model = YOLO(a.weights)
    paths = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in EXT)
    images = []
    for i in range(0, len(paths), a.batch):
        chunk = paths[i:i + a.batch]
        results = model.predict(source=[str(p) for p in chunk], imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                                max_det=a.max_det, device=a.device, verbose=False)
        for p, r in zip(chunk, results):
            b = r.boxes
            xyxyn = b.xyxyn.cpu().numpy()
            conf = b.conf.cpu().numpy()
            cls = b.cls.cpu().numpy()
            det = [[*map(float, xyxyn[k]), float(conf[k]), int(cls[k])] for k in range(len(conf))]
            name = p.name
            if a.hash_names:
                name = hashlib.sha1((a.salt + p.stem).encode()).hexdigest()[:12]
            images.append({"image": name, "gt": read_labels(Path(a.labels) / (p.stem + ".txt")), "det": det})
    json.dump({"weights": str(a.weights), "settings": {k: v for k, v in vars(a).items() if k not in ("salt",)},
               "images": images}, open(a.out, "w"))
    print(f"{len(images)} images written to {a.out}")


if __name__ == "__main__":
    main()
