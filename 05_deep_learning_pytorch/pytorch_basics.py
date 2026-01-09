"""PyTorch基础：张量、自动求导、最小训练循环
运行：
    python 05_deep_learning_pytorch/pytorch_basics.py
"""
from __future__ import annotations
import torch


def main():
    torch.manual_seed(0)

    # 张量与基本运算
    x = torch.randn(4, 3)
    w = torch.randn(3, 1, requires_grad=True)
    y = x @ w
    loss = (y ** 2).mean()
    loss.backward()

    print("x shape:", x.shape)
    print("w grad shape:", w.grad.shape)
    print("loss:", float(loss))

    # 最小训练：拟合 y = 2x + 1
    n = 256
    X = torch.rand(n, 1) * 6 - 3
    y = 2 * X + 1 + torch.randn(n, 1) * 0.3

    model = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for step in range(200):
        pred = model(X)
        l = torch.nn.functional.mse_loss(pred, y)
        opt.zero_grad()
        l.backward()
        opt.step()
        if (step + 1) % 50 == 0:
            print(step + 1, float(l))

    print("learned weight,bias:", model.weight.data.item(), model.bias.data.item())


if __name__ == "__main__":
    main()
