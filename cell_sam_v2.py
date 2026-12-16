import torch
from torch import nn
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from classification import encoder


class THGBackbone(nn.Module):
    out_channels = 256

    def __init__(self):
        super().__init__()
        self.vit = encoder()
        self.projection = nn.Conv2d(768, self.out_channels, 1)

    def forward(self, x):
        tokens = self.vit.forward_features(x)[:, 1:]
        b, _, h, w = x.shape
        grid = tokens.transpose(1, 2).reshape(b, 768, h // 16, w // 16)
        return {"0": self.projection(grid)}


def cell_sam_v2(num_classes=4, image_size=512):
    return MaskRCNN(
        THGBackbone(), num_classes=num_classes,
        min_size=image_size, max_size=image_size,
        rpn_anchor_generator=AnchorGenerator(((8, 16, 32, 64, 128),), ((.5, 1., 2.),)),
        box_roi_pool=MultiScaleRoIAlign(["0"], 7, 2),
        mask_roi_pool=MultiScaleRoIAlign(["0"], 14, 2),
        rpn_pre_nms_top_n_train=6000, rpn_pre_nms_top_n_test=6000,
        rpn_post_nms_top_n_train=3000, rpn_post_nms_top_n_test=3000,
        box_detections_per_img=1000)

