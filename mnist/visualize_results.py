"""把 MNIST 训练结果画成图片：测试样本预测图 + 训练曲线图。"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = "mnist.npz"
MODEL_PATH = "mnist_cnn.pt"
OUT_DIR = "."


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def main():
    d = np.load(DATA_PATH)
    x_test = torch.from_numpy(d["x_test"]).float().unsqueeze(1) / 255.0
    y_test = torch.from_numpy(d["y_test"]).long()

    model = Net()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        preds = model(x_test[:20]).argmax(1).tolist()
    true = y_test[:20].tolist()

    # 图1：20 张测试图 + 预测结果（绿色=认对，红色=认错）
    fig, axes = plt.subplots(4, 5, figsize=(10, 8))
    fig.suptitle("MNIST test predictions (green=correct, red=wrong)", fontsize=14)
    for i, ax in enumerate(axes.flat):
        ax.imshow(x_test[i, 0].numpy(), cmap="gray")
        ok = preds[i] == true[i]
        ax.set_title(f"true {true[i]} / pred {preds[i]}",
                     color="green" if ok else "red", fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/mnist_predictions.png", dpi=120)
    print("saved mnist_predictions.png")

    # 图2：训练曲线（用 mnist_output.txt 里的实测数值）
    epochs = [1, 2, 3]
    loss = [0.2301, 0.0583, 0.0413]
    train_acc = [0.9313, 0.9819, 0.9870]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, loss, "o-", color="tab:red", label="loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax1.set_xticks(epochs)
    ax2 = ax1.twinx()
    ax2.plot(epochs, train_acc, "s-", color="tab:blue", label="train acc")
    ax2.set_ylabel("train accuracy", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_ylim(0.85, 1.0)
    plt.title("MNIST training: loss down, accuracy up (test acc 98.85%)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/mnist_training_curve.png", dpi=120)
    print("saved mnist_training_curve.png")


if __name__ == "__main__":
    main()
