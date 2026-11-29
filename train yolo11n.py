#!/usr/bin/env python3
"""
Training configuration used in the study (YOLO11n, COCO-pretrained, Ultralytics 8.3.195).
Only the settings below are set explicitly; all other arguments are the Ultralytics
defaults of version 8.3.195 (optimizer='auto' resolves to AdamW, lr0 = 0.00125 for 4 classes).

  python "train yolo11n.py" --data data.yaml
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--name", default="train")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    model = YOLO("yolo11n.pt")  # COCO-pretrained nano model
    model.train(data=a.data, epochs=60, imgsz=640, batch=16, optimizer="auto", seed=0, deterministic=True,
                project=a.project, name=a.name, device=a.device)
    # best.pt = checkpoint with the highest validation fitness (0.1*mAP@0.5 + 0.9*mAP@0.5:0.95)


if __name__ == "__main__":
    main()
