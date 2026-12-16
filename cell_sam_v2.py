import torch
from torch import nn
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from classification import encoder, options, fit, image_paths, read_rgb
from PIL import Image, ImageDraw
import csv
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision.transforms.functional import to_tensor
from pycocotools import mask as mask_api
from pycocotools.cocoeval import COCOeval
import numpy as np
import json


class THGBackbone(nn.Module):
    out_channels = 256

    def __init__(self, weights):
        super().__init__()
        self.vit = encoder(weights)
        self.projection = nn.Conv2d(768, self.out_channels, 1)

    def forward(self, x):
        tokens = self.vit.forward_features(x)[:, 1:]
        b, _, h, w = x.shape
        grid = tokens.transpose(1, 2).reshape(b, 768, h // 16, w // 16)
        return {"0": self.projection(grid)}


def cell_sam_v2(num_classes=4, image_size=512, weights="THG-ViT.pth"):
    return MaskRCNN(
        THGBackbone(weights), num_classes=num_classes,
        min_size=image_size, max_size=image_size,
        rpn_anchor_generator=AnchorGenerator(((8, 16, 32, 64, 128),), ((.5, 1., 2.),)),
        box_roi_pool=MultiScaleRoIAlign(["0"], 7, 2),
        mask_roi_pool=MultiScaleRoIAlign(["0"], 14, 2),
        rpn_pre_nms_top_n_train=6000, rpn_pre_nms_top_n_test=6000,
        rpn_post_nms_top_n_train=3000, rpn_post_nms_top_n_test=3000,
        box_detections_per_img=1000)


CLASSES = ["normal", "tumor", "immune"]


class Cells(CocoDetection):
    def __getitem__(self, index):
        image, annotations = super().__getitem__(index)
        width, height = image.size
        boxes, labels, masks = [], [], []
        for ann in annotations:
            if ann.get("iscrowd", 0):
                continue
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0 or ann["category_id"] not in (1, 2, 3):
                raise ValueError(f"Check annotation {ann['id']} for invalid box or category")
            mask = self.coco.annToMask(ann)
            if mask.shape != (height, width) or not mask.any():
                raise ValueError(f"Invalid mask in annotation {ann['id']}")
            boxes.append([x, y, x+w, y+h])
            labels.append(ann["category_id"])
            masks.append(mask)
        return to_tensor(image), dict(
            boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            labels=torch.tensor(labels, dtype=torch.long),
            masks=torch.from_numpy(np.asarray(masks, dtype=np.uint8).reshape(-1, height, width)),
            image_id=torch.tensor(self.ids[index]))


def collate(batch):
    return tuple(zip(*batch))


def evaluate(coco, results, out=None):
    from pycocotools.coco import COCO
    coco.dataset.setdefault("info", {})
    metrics = {}
    for kind in ("bbox", "segm"):
        key = "bbox" if kind == "bbox" else "segmentation"
        rows = [dict(image_id=r["image_id"], category_id=r["category_id"],
                     score=r["score"], **{key: r[key]}) for r in results]
        if rows:
            predictions = coco.loadRes(rows)
        else:
            predictions = COCO()
            predictions.dataset = dict(images=coco.dataset["images"],
                                       categories=coco.dataset["categories"], annotations=[])
            predictions.createIndex()
        ev = COCOeval(coco, predictions, kind)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        scores = {"AP": float(ev.stats[0]), "AP50": float(ev.stats[1])}
        for k, category in enumerate(ev.params.catIds):
            precision = ev.eval["precision"][:, :, k, 0, -1]
            valid = precision[precision >= 0]
            scores[CLASSES[category-1]] = float(valid.mean()) if valid.size else None
        metrics[kind] = scores
    if out is not None:
        (out/"metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


@torch.inference_mode()
def infer(model, args, dataset, validation=False):
    out = args.out
    if not validation:
        out.mkdir(parents=True, exist_ok=True)
    if dataset is None:
        items = enumerate(image_paths(args.data), start=1)
    else:
        items = ((i, (args.val_data if validation else args.data)/dataset.coco.imgs[i]["file_name"]) for i in dataset.ids)
    results = []
    import io
    output = io.StringIO() if validation else (out/"counts.csv").open("w", encoding="utf8", newline="")
    with output as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "image", *CLASSES])
        for i, path in items:
            image = read_rgb(path)
            pred = model([to_tensor(image).to(args.device)])[0]
            counts = [0, 0, 0]
            draw = ImageDraw.Draw(image)
            for box, label, score, mask in zip(pred["boxes"].tolist(), pred["labels"].tolist(),
                                                pred["scores"].tolist(), pred["masks"]):
                if dataset is None and score < args.threshold:
                    continue
                binary = (mask[0] >= .5).byte().cpu().numpy()
                rle = mask_api.encode(np.asfortranarray(binary))
                rle["counts"] = rle["counts"].decode("ascii")
                x, y, right, bottom = box
                results.append(dict(image_id=i, category_id=label, score=score,
                                    bbox=[x, y, right-x, bottom-y], segmentation=rle))
                if not validation and score >= args.threshold:
                    counts[label-1] += 1
                    color = ("white", "dodgerblue", "red")[label-1]
                    image.paste(color, (0, 0, image.width, image.height), Image.fromarray(binary*90))
                    draw.rectangle(box, outline=color)
            if validation:
                continue
            writer.writerow([i, path.name if args.data.is_file() else path.relative_to(args.data), *counts])
            image.save(out/f"{i}_overlay.png")
    if validation:
        return evaluate(dataset.coco, results)["segm"]["AP"]
    (out/"instances.json").write_text(json.dumps(results))
    if dataset is not None:
        evaluate(dataset.coco, results, out)


def main():
    args = options(cells=True)
    data = None
    if args.mode != "predict":
        data = Cells(args.data, args.annotations)
        if set(data.coco.cats) != {1, 2, 3} or not len(data):
            raise ValueError("Expected images with COCO categories 1 normal, 2 tumor and 3 immune")
    if args.mode == "train":
        model = cell_sam_v2(image_size=args.size, weights=args.weights)
        loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
        validate = None
        if args.val_data:
            val = Cells(args.val_data, args.val_annotations)
            if val.coco.cats != data.coco.cats or not len(val):
                raise ValueError("Check validation categories and images")

            def validate(net):
                score = infer(net, args, val, validation=True)
                if score < 0:
                    raise ValueError("No evaluable validation masks")
                return score
        return fit(model.to(args.device), loader, args, {"size": args.size, "classes": CLASSES},
                   cells=True, validate=validate)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = cell_sam_v2(image_size=ck["size"], weights=None)
    model.load_state_dict(ck["model"])
    infer(model.to(args.device).eval(), args, data)


if __name__ == "__main__":
    main()
