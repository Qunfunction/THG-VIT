# THG-ViT

**Interpretable foundation model for intraoperative third harmonic generation microscopy of lung and central nervous system tumors**

*Manuscript submitted.*

Both workflows fine-tune the same self-supervised THG-ViT encoder (ViT-B/16). Use separate checkpoints for each dataset and task. The commands below are examples for a single split.

## Setup

Use Python 3.9–3.11. Run the commands in the repository root.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 timm==1.0.27 pycocotools==2.0.10 scikit-learn numpy pillow
```

Place `THG-ViT.pth` in this directory or pass `--weights PATH` when training. This file contains the pretrained encoder only. Test and prediction load the complete fine-tuned checkpoint.

Encoder SHA-256: `c694448e05fe2c1617a3117a5b100d6c5f3d8fffd77a0268a09269e1eff43276`

Prepare separate training, validation and test splits. Use RGB image patches with consistent channel order and intensity scaling. Convert raw high-bit-depth microscopy data to 8-bit RGB before use. Use a separate output directory for each run.

## Image classification

Create one subdirectory per class under each split, e.g. `lung/train/CIS/001.png`. For lung tissue, use CIS, carcinoid, dysplasia, metaplasia, normal and SCC. Other classification tasks can use any two or more classes. Use the same nonempty class folders for validation and testing. The script infers the class order from training folders and saves it with the checkpoint.

```bash
python classification.py train --data lung/train --val-data lung/val --weights THG-ViT.pth --checkpoint lung.pt --epochs 10 --batch-size 16 --lr 0.0001
python classification.py test --data lung/test --checkpoint lung.pt --out results/lung
python classification.py predict --data new_images --checkpoint lung.pt --out results/lung_new
```

The model uses 224 × 224 images, ImageNet normalization and a linear classifier on the final CLS token. Validation selects the epoch with the highest accuracy. Testing writes image-level probabilities and predictions to `predictions.csv`, a confusion matrix (true classes in rows) to `confusion.csv` and accuracy, macro one-vs-rest AUC, macro sensitivity and macro specificity to `metrics.json`. All scores use the 0–1 scale.

## Cell-SAM v2

Fine-tune the THG-ViT backbone, feature projection and torchvision Mask R-CNN heads jointly for detection, cell classification and instance segmentation. Run the workflow separately for brain and lung data.

Use COCO instance JSON with image paths relative to the image directory. Each cell requires a unique annotation ID, image ID, category ID, pixel box `[x, y, width, height]`, segmentation (polygon or RLE), area and `iscrowd: 0`. Use 1 for normal cells, 2 for tumor cells and 3 for immune cells. The model reserves 0 for background.

```bash
python cell_sam_v2.py train --data brain/train --annotations brain/train.json --val-data brain/val --val-annotations brain/val.json --weights THG-ViT.pth --checkpoint brain_cells.pt --size 512 --epochs 10 --batch-size 1 --lr 0.00001
python cell_sam_v2.py test --data brain/test --annotations brain/test.json --checkpoint brain_cells.pt --out results/brain
python cell_sam_v2.py predict --data new_images --checkpoint brain_cells.pt --threshold 0.5 --out results/brain_new
```

Validation selects the epoch with the highest mask AP. Testing reports COCO box and mask AP, AP50 and per-class AP in `metrics.json`. COCO AP averages IoU thresholds from 0.50 to 0.95 with up to 100 detections per image per category. The model returns up to 1,000 instances per image across classes. Detection AP uses the predicted class and bounding box together.

- `instances.json` stores image IDs, predicted categories, confidence scores, pixel boxes and RLE masks. Test evaluation uses all model outputs. Prediction filters by confidence.
- `counts.csv` maps image IDs to filenames and gives counts by class. Counts and overlays use `--threshold` (default 0.5).
- `<image_id>_overlay.png` shows predicted boxes and masks in white (normal), blue (tumor) and red (immune).

## Common options

Both training scripts update the encoder and task heads using AdamW and a cosine learning-rate schedule. Omit validation arguments to save the last epoch. Both prediction commands accept a single unlabeled image or a directory. Keep output files outside the input directory. GPU selection is automatic. Use `--device cpu` for CPU execution or reduce `--batch-size` if memory is limited.

[Lung and pleural biopsy dataset on DataverseNL](https://doi.org/10.34894/ZZYU9M)
