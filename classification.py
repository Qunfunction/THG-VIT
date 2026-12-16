import torch
import timm
from torch import nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from pathlib import Path

WEIGHTS = Path(__file__).with_name("THG-ViT.pth")


def encoder():
    model = timm.create_model("vit_base_patch16_224", num_classes=0, dynamic_img_size=True)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model


def classifier():
    model = encoder()
    model.reset_classifier(6)
    return model


def train(root):
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406], [.229,.224,.225])])
    data = datasets.ImageFolder(root, transform)
    if len(data.classes) != 6:
        raise ValueError("Expected six class directories")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = classifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10, eta_min=1e-6)
    loader = DataLoader(data, batch_size=16, shuffle=True)
    for epoch in range(10):
        model.train()
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        scheduler.step()
        print("Epoch", epoch+1, "last batch loss", loss.item())
    torch.save(dict(model=model.state_dict(), classes=data.classes), "lung_classifier.pt")


if __name__ == "__main__":
    import sys
    train(sys.argv[1])
