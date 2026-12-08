# MNIST 手写数字识别

PyTorch CNN（2 层卷积 + 2 层全连接，421,642 个参数），CPU 训练。

```bash
python3 mnist_demo.py        # 训练 3 个 epoch，自动下载 MNIST 数据
python3 visualize_results.py # 画预测图和训练曲线（需先跑完训练）
```

实测（4 核 CPU，约 182.6 秒）：

| epoch | loss | 训练准确率 |
|---|---|---|
| 1 | 0.2301 | 93.13% |
| 2 | 0.0583 | 98.19% |
| 3 | 0.0413 | 98.70% |

测试准确率 **98.85%**（9885/10000）。

![前 20 张测试图预测](mnist_predictions.png)
![训练曲线](mnist_training_curve.png)
