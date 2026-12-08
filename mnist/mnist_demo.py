"""MNIST 手写数字识别小 demo：PyTorch CNN，CPU 训练。

模型：Conv(1->32) + ReLU + MaxPool + Conv(32->64) + ReLU + MaxPool
      + Flatten + Linear(3136->128) + ReLU + Linear(128->10)
数据：MNIST（tf-keras 镜像 mnist.npz，60k 训练 / 10k 测试）
训练：3 个 epoch，batch 128，Adam(lr=1e-3)，4 核 CPU
"""
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DATA_PATH = "mnist.npz"
EPOCHS = 3
BATCH = 128


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 14 -> 7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    print(f"torch {torch.__version__}, device: CPU, threads: {torch.get_num_threads()}")

    print("downloading MNIST ...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    d = np.load(DATA_PATH)
    x_train = torch.from_numpy(d["x_train"]).float().unsqueeze(1) / 255.0
    y_train = torch.from_numpy(d["y_train"]).long()
    x_test = torch.from_numpy(d["x_test"]).float().unsqueeze(1) / 255.0
    y_test = torch.from_numpy(d["y_test"]).long()
    print(f"train {tuple(x_train.shape)}  test {tuple(x_test.shape)}")

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=512)

    model = Net()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params:,}")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(xb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(xb)
        print(f"epoch {epoch}: loss {total_loss / total:.4f}, train acc {correct / total:.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            correct += (model(xb).argmax(1) == yb).sum().item()
    test_acc = correct / len(y_test)
    print(f"test accuracy: {test_acc:.4f} ({correct}/{len(y_test)})")
    print(f"total time: {time.time() - t0:.1f}s")

    # 展示 10 个测试样本的预测
    with torch.no_grad():
        preds = model(x_test[:10]).argmax(1).tolist()
    print("first 10 test samples: true", y_test[:10].tolist())
    print("first 10 test samples: pred", preds)

    torch.save(model.state_dict(), "mnist_cnn.pt")
    print("model saved to mnist_cnn.pt")


if __name__ == "__main__":
    main()
