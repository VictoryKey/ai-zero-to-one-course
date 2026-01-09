"""项目2推理脚本：加载权重并预测单张图片（示例）
说明：
- 这里用CIFAR10测试集中的一张图作为演示，不依赖外部图片文件
运行：
    python 08_projects/project2_image_classifier/infer.py
"""
from __future__ import annotations
import torch
from torch import nn
from torchvision import datasets, transforms


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.classifier(x)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tfm = transforms.Compose([transforms.ToTensor()])
    test_ds = datasets.CIFAR10(root="data", train=False, download=True, transform=tfm)

    x, y = test_ds[0]
    x = x.unsqueeze(0).to(device)

    model = SmallCNN().to(device)
    model.load_state_dict(torch.load("artifacts/cifar10_cnn.pt", map_location=device))
    model.eval()
    with torch.no_grad():
        logits = model(x)
        pred = int(logits.argmax(1).item())
    print("true:", y, "pred:", pred)


if __name__ == "__main__":
    main()
