# YOLOv11n localization and Wagner classification of diabetic foot ulcers

Code and non-identifiable outputs for the study *Localization and Wagner Classification of Diabetic Foot Ulcers in
Clinical Photographs Using YOLOv11: An Internal Image-Level Evaluation*.

The repository contains everything needed to repeat the training, export the model predictions and regenerate all
metrics, confidence intervals, confusion matrix and curves with a single evaluation script. Clinical photographs and
annotations are not included (see [Data access](#data-access)).

## Repository contents

| Path | Description |
|---|---|
| `train yolo11n.py` | Training configuration of the study (YOLO11n, COCO-pretrained, 60 epochs) |
| `export predictions.py` | Runs a checkpoint on one split and stores predictions and ground truth as JSON (image names hashed) |
| `evaluate dfu.py` | Unified evaluation: threshold selection on validation, one test pass, bootstrap confidence intervals, figures |
| `make split.py` | Seeded, grade-stratified or patient-level partition generator (optional; not used for the reported split) |
| `test synthetic.py` | Self-test of the evaluation code on synthetic predictions (no images, no GPU) |
| `yolo11 dfu training and evaluation.ipynb` | Colab notebook: training, prediction export, evaluation, output archive |
| `dataset audit and example figures.ipynb` | Colab notebook: original image counts, partition manifest, near-duplicate check, example figures |
| `data.yaml`, `requirements.txt` | Dataset configuration (four classes) and dependencies |
| `outputs/` | Outputs of the reported run (listed below) |

### Outputs

| Path | Description |
|---|---|
| `outputs/training run/` | `weights/best.pt` (5.4 MB), `args.yaml`, `results.csv` and training curves |
| `outputs/validation predictions.json`, `outputs/test predictions.json` | Predictions and ground truth with hashed image names |
| `outputs/results main/` | Evaluation of the test split: `results.json`, `metrics summary.csv`, `metrics unrounded.csv`, `confusion matrix test.csv`, `confusion matrix.*`, `pr and f1 curves.*` |
| `outputs/results validation as test/` | Optimistic reference (validation split evaluated as test); not a performance estimate |
| `outputs/dataset audit.json`, `outputs/dataset counts.json` | Image and wound counts per partition and grade |
| `outputs/split manifest.csv` | Hashed source-image identifiers per partition (no file names, no patient data) |
| `outputs/near duplicate check.json` | Perceptual-hash comparison between partitions |
| `outputs/roboflow export info.txt`, `outputs/environment.txt`, `outputs/ultralytics validation log.txt` | Export settings, software versions, validator cross-check |

## Environment

* Training and prediction export: Python 3.10+, `ultralytics==8.3.195`. The reported run used Python 3.13, PyTorch 2.14.1 (CUDA 13.0)
  on a Google Colab Tesla T4 (`outputs/environment.txt`).
* Evaluation only: Python 3.10+, `numpy`, `matplotlib`, `pillow` (CPU; no images, no GPU, no ultralytics).

File names contain spaces, so quote them on the command line.

```
pip install -r requirements.txt
python "test synthetic.py"        # should end with "OK: ..."
```

## Reproducing the results

1. **Dataset.** Roboflow YOLO export, project `ojan/dfu-n-2-293mi`, **version 10**, with folders `train/`, `valid/`, `test/` and the class
   order of `data.yaml` (`grade-1` to `grade-4` = Wagner grades 1 to 4). Pre-processing: auto-orientation and resize to 640 × 640 (stretch).
   Offline augmentation (random 90-degree rotation) on the training subset only.
2. **Partition.** The 1,792 original images were randomly assigned by Roboflow to 1,254 training, 179 validation and 359 test images (70/10/20).
   The training images were expanded to 3,451 files (4,206 wounds); validation has 214 and test 428 wounds. 1,856 image-grade entries correspond to
   the 1,792 images because 64 images (49 training, 5 validation, 10 test) contain more than one grade.
3. **Training.**
   ```
   python "train yolo11n.py" --data data.yaml
   ```
   YOLO11n, 60 epochs, batch 16, 640 px, `optimizer="auto"` (AdamW), seed 0, deterministic; all other arguments are Ultralytics 8.3.195 defaults.
   `best.pt` is the checkpoint with the highest validation fitness (0.1 × mAP@0.5 + 0.9 × mAP@0.5:0.95).
4. **Export predictions** (same settings for both splits: confidence floor 0.001, NMS IoU 0.7, 640 px, at most 300 detections):
   ```
   python "export predictions.py" --weights runs/detect/train/weights/best.pt --images dataset/valid/images --labels dataset/valid/labels --out "validation predictions.json" --hash-names
   python "export predictions.py" --weights runs/detect/train/weights/best.pt --images dataset/test/images  --labels dataset/test/labels  --out "test predictions.json" --hash-names
   ```
5. **Evaluate.**
   ```
   python "evaluate dfu.py" --val "validation predictions.json" --test "test predictions.json" --out results --boot 2000 --seed 0 --dpi 600
   ```
   The confidence threshold is selected on the validation predictions only (maximum of the macro-averaged F1-confidence curve) and applied once
   to the test predictions. The evaluation needs only the two JSON files in `outputs/`, so steps 1 to 4 can be skipped; running it on those files
   reproduces `outputs/results main/` exactly.

## Metric definitions

* Matching at IoU 0.5; one-to-one, class-aware matching (highest-confidence detection per ground-truth box), identical for AP, precision, recall, F1 and the confusion matrix.
* TP is the diagonal cell; FP is the row sum minus the diagonal; FN is the column sum minus the diagonal. Rows are predicted classes, columns are true classes;
  the background row holds missed wounds and the background column holds false detections. Background is not a population of ulcer-free images
  (every image contains at least one ulcer), so specificity and true negatives are not defined.
* F1 is computed from unrounded precision and recall; macro values are unweighted means over the four classes.
* AP is the area under the 101-point interpolated precision-recall curve over all detections with confidence of at least 0.001; mAP@0.5 does not depend on the threshold.
* The confidence score is the detector's class confidence, not a calibrated probability.
* 95% confidence intervals: percentile bootstrap over test images (2,000 resamples, seed 0) with the threshold held fixed. Resampling is at image level because
  patient identifiers are unavailable, so intervals may be too narrow.

## Limitations of the partition

The split is image-level, not patient-level, because patient identifiers were removed. A perceptual-hash check (`outputs/near duplicate check.json`) found
six test images that are near-identical to training images (Hamming distance 0 to 2 of 256 bits) and one such validation image (distance 13). Test estimates may
therefore be slightly optimistic.

## Data access

Images, annotation files and the named per-subset image lists are held by the clinic that provided the records and cannot be published. Requests go to the
corresponding author (andiisnayunita@unhas.ac.id), are forwarded to the clinic, and are released only after institutional approval, ethics clearance and a
data-use agreement.
