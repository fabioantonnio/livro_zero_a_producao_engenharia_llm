import torch.nn as nn
from ..blocks import ConvNormAct


def make_vgg_layers(cfg: list, batch_norm: bool = False):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers.append(nn.MaxPool2d(2, stride=2))
        else:
            conv = ConvNormAct(in_channels, v, 3, padding=1,
                              norm_layer=nn.BatchNorm2d if batch_norm else None)
            layers.append(conv)
            in_channels = v
    return nn.Sequential(*layers)


VGG_CONFIGS = {
    'A':  [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],  # VGG11
    'B':  [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],  # VGG13
    'D':  [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],  # VGG16
    'E':  [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],  # VGG19
}


class VGG(nn.Module):
    def __init__(self, config: str = 'D', batch_norm: bool = True, num_classes: int = 1000):
        super().__init__()
        self.features = make_vgg_layers(VGG_CONFIGS[config], batch_norm)
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x