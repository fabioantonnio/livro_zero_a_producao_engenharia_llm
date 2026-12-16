import torch.nn as nn
from ..blocks import ConvNormAct


class AlexNet(nn.Module):
    """
    AlexNet (Krizhevsky et al., 2012):
    - ReLU (não saturante)
    - Dropout (regularização)
    - Data Augmentation
    - SGD com momentum
    """
    def __init__(self, num_classes: int = 1000, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            ConvNormAct(3, 64, kernel_size=11, stride=4, padding=2),
            nn.MaxPool2d(3, stride=2),
            ConvNormAct(64, 192, kernel_size=5, padding=2),
            nn.MaxPool2d(3, stride=2),
            ConvNormAct(192, 384, kernel_size=3, padding=1),
            ConvNormAct(384, 256, kernel_size=3, padding=1),
            ConvNormAct(256, 256, kernel_size=3, padding=1),
            nn.MaxPool2d(3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x