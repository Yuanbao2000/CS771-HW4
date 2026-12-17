from collections import OrderedDict

from torch import nn
from torchvision.models import Swin_T_Weights, swin_t


class SwinTinyBackbone(nn.Module):
    """Expose Swin-T stages at strides 8, 16 and 32 in NCHW order."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = swin_t(weights=weights).features

    def forward(self, images):
        features = OrderedDict()
        x = images
        for index, stage in enumerate(self.features):
            x = stage(x)
            if index in (3, 5, 7):
                features[f"stage{(index + 1) // 2}"] = x.permute(0, 3, 1, 2).contiguous()
        return features
