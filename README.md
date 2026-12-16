# THG-ViT

**Interpretable foundation model for intraoperative third harmonic generation microscopy of lung and central nervous system tumors**

Zequn Sun¹, Yuchen Wu¹, Qiyu Bo¹, Xianghui Wang¹, Zhiqing Zhang¹˒²˒³*, and Shengjiang Chang¹˒³*

*Manuscript submitted.* Asterisks denote corresponding authors.

## Encoder and lung classification

Install torch 2.6, torchvision 0.21 and timm 1.0.27. Place the separately distributed file `THG-ViT.pth` beside `classification.py`. This file contains the self-supervised ViT-B/16 encoder only.

Run `python classification.py train/` with one subdirectory per lung class (CIS, carcinoid, dysplasia, metaplasia, normal and SCC). This example fine-tunes the encoder and a linear head on the final CLS token. It saves the last epoch and class order in lung_classifier.pt. Supply only your training split.

## Cell-SAM v2

`from cell_sam_v2 import cell_sam_v2` and call `model = cell_sam_v2()` to build the instance segmentation example with a THG-ViT backbone and torchvision Mask R-CNN heads. Train the new projection and detection heads before inference. Provide RGB tensors in [0,1] and targets with boxes (xyxy), labels (1 normal, 2 tumor, 3 immune) and binary instance masks. Zero denotes background.

The RPN retains up to 6,000 proposals before NMS and 3,000 after NMS. The final limit is 1,000 instances per image, following [PCA-SAM](https://github.com/Qunfunction/PCA-SAM).

[Lung and pleural biopsy dataset on DataverseNL](https://doi.org/10.34894/ZZYU9M)

