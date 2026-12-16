"""Fine-tune and evaluate THG-ViT on labeled RGB THG images."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def encoder(weights=None):
    model = timm.create_model("vit_base_patch16_224", num_classes=0, dynamic_img_size=True)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model


def options(cells=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "test", "predict"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--val-data", type=Path)
    parser.add_argument("--weights", default="THG-ViT.pth")
    parser.add_argument("--checkpoint", default="cells.pt" if cells else "lung.pt", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1 if cells else 16)
    parser.add_argument("--lr", type=float, default=1e-5 if cells else 1e-4)
    parser.add_argument("--seed", type=int, default=42)
    if cells:
        parser.add_argument("--annotations", type=Path)
        parser.add_argument("--val-annotations", type=Path)
        parser.add_argument("--size", type=int, default=512)
        parser.add_argument("--threshold", type=float, default=.5)
    args = parser.parse_args()
    if cells and bool(args.val_data) != bool(args.val_annotations):
        parser.error("Use --val-data and --val-annotations together")
    if cells and args.mode != "predict" and not args.annotations:
        parser.error("Provide --annotations for training or testing")
    if cells and (not .05 <= args.threshold <= 1 or args.size < 32):
        parser.error("Expected threshold in [0.05,1] and size >= 32")
    if args.mode == "train" and args.checkpoint.resolve() == Path(args.weights).resolve():
        parser.error("Use a separate path for the fine-tuned checkpoint")
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Use positive epochs, batch size and learning rate")
    torch.manual_seed(args.seed)
    return args


def fit(model, loader, args, metadata, cells=False, validate=None):
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-6)
    best = -float("inf")
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for images, targets in loader:
            opt.zero_grad(set_to_none=True)
            if cells:
                x = [im.to(args.device) for im in images]
                y = [{k: v.to(args.device) for k, v in t.items()} for t in targets]
                loss = sum(model(x, y).values())
            else:
                loss = nn.functional.cross_entropy(model(images.to(args.device)), targets.to(args.device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            opt.step()
            total += loss.item() * len(images)
        scheduler.step()
        print(f"Epoch {epoch+1}/{args.epochs}, mean loss {total/len(loader.dataset):.5f}")
        if validate is not None:
            model.eval()
            with torch.inference_mode():
                score = float(validate(model))
            print(f"Validation score {score:.5f}")
            if score <= best:
                continue
            best = score
        elif epoch + 1 != args.epochs:
            continue
        torch.save(dict(model=model.state_dict(), epoch=epoch+1, **metadata), args.checkpoint)


def image_paths(path):
    paths = [path] if path.is_file() else sorted(
        p for p in path.rglob("*") if p.suffix.lower() in datasets.folder.IMG_EXTENSIONS and p.is_file())
    if not paths:
        raise ValueError("No input images found")
    return paths


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def main():
    args = options()
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    data = None if args.mode == "predict" else datasets.ImageFolder(args.data, transform)
    if args.mode == "train":
        if len(data.classes) < 2:
            raise ValueError("Use at least two class directories")
        model = encoder(args.weights)
        model.reset_classifier(len(data.classes))
        loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
        validate = None
        if args.val_data:
            val = datasets.ImageFolder(args.val_data, transform)
            if val.classes != data.classes:
                raise ValueError("Validation and training class names differ")
            val_loader = DataLoader(val, batch_size=args.batch_size)

            def validate(net):
                correct = sum((net(x.to(args.device)).argmax(1).cpu() == y).sum().item()
                              for x, y in val_loader)
                return correct / len(val)
        return fit(model.to(args.device), loader, args, {"classes": data.classes}, validate=validate)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    classes = ck["classes"]
    if data is not None and data.classes != classes:
        raise ValueError("Test and training class names differ")
    model = encoder()
    model.reset_classifier(len(classes))
    model.load_state_dict(ck["model"])
    model.to(args.device).eval()
    paths = [Path(p) for p, _ in data.samples] if data is not None else image_paths(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    probabilities = []
    with torch.inference_mode(), (args.out/"predictions.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["image", "true", "predicted", *classes])
        for start in range(0, len(paths), args.batch_size):
            batch = paths[start:start+args.batch_size]
            x = torch.stack([transform(read_rgb(p)) for p in batch])
            p = model(x.to(args.device)).softmax(1).cpu().numpy()
            probabilities.append(p)
            for j, (path, row) in enumerate(zip(batch, p)):
                name = path.name if args.data.is_file() else path.relative_to(args.data)
                truth = classes[data.targets[start+j]] if data is not None else ""
                w.writerow([name, truth, classes[row.argmax()], *row])
    if data is None:
        return
    y = np.asarray(data.targets)
    p = np.concatenate(probabilities)
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    tp = cm.diagonal()
    tn = len(y) - cm.sum(0) - cm.sum(1) + tp
    metrics = dict(classes=classes, accuracy=float((y == pred).mean()),
                   macro_auc=float(roc_auc_score(np.eye(len(classes))[y], p, average="macro")),
                   macro_sensitivity=float((tp/cm.sum(1)).mean()),
                   macro_specificity=float((tn/(len(y)-cm.sum(1))).mean()))
    print(metrics)
    (args.out/"metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savetxt(args.out/"confusion.csv", cm, delimiter=",", fmt="%d")


if __name__ == "__main__":
    main()
