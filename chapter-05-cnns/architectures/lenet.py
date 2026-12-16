import torch.nn as nn
from ..blocks import ConvNormAct


class LeNet5(nn.Module):
    """
    LeNet-5 original (LeCun et al., 1998):
    Conv(6, 5x5) -> Pool -> Conv(16, 5x5) -> Pool -> FC(120) -> FC(84) -> FC(10)
    Input: 32x32x1 (MNIST padded)
    Activations: tanh nas conv/FC, output usa softmax via CrossEntropy
    """
    def __init__(self, num_classes: int = 10, input_channels: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            ConvNormAct(input_channels, 6, kernel_size=5, padding=2,
                       norm_layer=None, act_layer=nn.Tanh),
            nn.AvgPool2d(2, stride=2),
            ConvNormAct(6, 16, kernel_size=5, padding=0,
                       norm_layer=None, act_layer=nn.Tanh),
            nn.AvgPool2d(2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 6 * 6, 120),
            nn.Tanh(),
            nn.Linear(120, 84),
            nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x