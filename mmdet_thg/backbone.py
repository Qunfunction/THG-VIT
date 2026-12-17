import timm
import torch
from mmdet.registry import MODELS
from torch import nn
from torch.nn import functional as F


@MODELS.register_module()
class THGViT(nn.Module):
    """Convert ViT-B/16 patch tokens to stride 4, 8, 16, 32 and 64 maps."""

    def __init__(self, weights=None):
        super().__init__()
        self.weights = weights
        self.encoder = timm.create_model(
            'vit_base_patch16_224', num_classes=0, dynamic_img_size=True)
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(768, 256, 1), nn.GroupNorm(32, 256))
            for _ in range(4)
        ])

    def init_weights(self):
        if self.weights:
            state = torch.load(self.weights, map_location='cpu', weights_only=True)
            self.encoder.load_state_dict(state, strict=True)

    def forward(self, images):
        b, _, h, w = images.shape
        tokens = self.encoder.forward_features(images)[:, 1:]
        grid = tokens.transpose(1, 2).reshape(b, 768, h // 16, w // 16)
        maps = [F.interpolate(proj(grid), size=(h // stride, w // stride),
                              mode='bilinear', align_corners=False)
                for proj, stride in zip(self.projections, (4, 8, 16, 32))]
        maps.append(F.max_pool2d(maps[-1], 1, stride=2))
        return tuple(maps)
