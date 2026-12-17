# THG-ViT

**Interpretable foundation model for intraoperative third harmonic generation microscopy of lung and central nervous system tumors**

*Manuscript submitted.*

This repository provides the pretrained THG-ViT encoder and fine-tuning code for tissue classification and single-cell analysis, including cell detection, classification and instance segmentation.

## Setup for classification and torchvision

Use Python 3.9–3.11. Run the commands in the repository root.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 timm==1.0.27 pycocotools==2.0.10 scikit-learn numpy pillow
```
## Pretrained weights

The self-supervised THG-ViT encoder (ViT-B/16) is available for download below.

| Model | Backbone | Download | Extraction Code |
|-------|----------|----------|-----------------|
| THG-ViT | ViT-B/16 | [Baidu Netdisk](https://pan.baidu.com/s/1PXpoCcbTW0j5IBpcENnrzQ) | `pube` |

Download `THG-ViT.pth` and place it in the repository root, or use `--weights PATH` (`--cfg-options model.backbone.weights=PATH` for MMDetection).

The released checkpoint contains only the pretrained encoder weights. Testing and inference require task-specific fine-tuned checkpoints.


## Image classification

Create one subdirectory per class under each split, e.g. `lung/train/CIS/001.png`. For lung tissue, use CIS, carcinoid, dysplasia, metaplasia, normal and SCC. Other classification tasks can use any two or more classes. Use the same nonempty class folders for validation and testing. 

```bash
python classification.py train --data lung/train --val-data lung/val --weights THG-ViT.pth --checkpoint lung.pt --epochs 10 --batch-size 16 --lr 0.0001
python classification.py test --data lung/test --checkpoint lung.pt --out results/lung
python classification.py predict --data new_images --checkpoint lung.pt --out results/lung_new
```


## Cell-SAM v2

Cell-SAM v2 uses the pretrained THG-ViT encoder for cell detection, classification and instance segmentation. Fine-tune the model separately for brain and lung datasets.

### MMDetection

Use a separate environment with PyTorch 1.13.1, torchvision 0.14.1, timm 1.0.22, MMEngine 0.10.7, MMCV 2.1.0 and MMDetection 3.3.0. Each data root contains `train/`, `val/`, `test/` and matching COCO JSON files with categories `normal`, `tumor`, `immune`.

```bash
python -m pip install --no-build-isolation ./mmdetection
python -m mmdet_thg.run train --data brain --work-dir work_dirs/brain
python -m mmdet_thg.run test --data brain --checkpoint work_dirs/brain/epoch_10.pth
python -m mmdet_thg.run predict --data new_images --checkpoint work_dirs/brain/epoch_10.pth --work-dir results/brain
```

### Torchvision

```bash
python cell_sam_v2.py train --data brain/train --annotations brain/train.json --val-data brain/val --val-annotations brain/val.json --weights THG-ViT.pth --checkpoint brain_cells.pt --size 512 --epochs 10 --batch-size 1 --lr 0.00001
python cell_sam_v2.py test --data brain/test --annotations brain/test.json --checkpoint brain_cells.pt --out results/brain
python cell_sam_v2.py predict --data new_images --checkpoint brain_cells.pt --threshold 0.5 --out results/brain_new
```



## Classification and torchvision options

Both training scripts update the encoder and task heads using AdamW and a cosine learning-rate schedule. Both prediction commands accept a single unlabeled image or a directory. Keep output files outside the input directory. GPU selection is automatic. Use `--device cpu` for CPU execution or reduce `--batch-size` if memory is limited.

[Lung and pleural biopsy dataset on DataverseNL](https://doi.org/10.34894/ZZYU9M)
