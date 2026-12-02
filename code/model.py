"""适用于 32×32 图像的六层卷积网络。"""
import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels in (32, 64, 128):
            for _ in range(2):
                layers += [nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                           nn.BatchNorm2d(out_channels), nn.ReLU(inplace=False)]
                in_channels = out_channels
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    model = SmallCNN()
    print(model)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    print("output:", tuple(model(torch.randn(2, 3, 32, 32)).shape))
