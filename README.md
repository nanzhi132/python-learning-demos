# Python 学习 Demo 合集

自学 Python 时动手跑过的小项目：深度学习、目标检测、电力系统潮流计算、考研数学第 8 章（曲线积分与曲面积分）数值验证。全部在普通 CPU 上跑通过，不需要 GPU。

## 目录

| 目录 | 内容 | 实测结果 |
|---|---|---|
| `mnist/` | PyTorch CNN 手写数字识别（MNIST） | 测试准确率 **98.85%**（9885/10000），3 个 epoch，约 3 分钟 |
| `yolo/` | YOLO11n 目标检测（ONNX Runtime，CPU） | 样例图检出 5 个目标（bus 0.94），推理 0.48 秒 |
| `powerflow/` | pandapower 潮流计算：IEEE 14 节点 + 自建 10 节点系统 | 均收敛（牛顿-拉夫逊法） |
| `math/` | 考研数学第 8 章数值验证：第一类曲线积分、格林公式、高斯公式、斯托克斯公式 | 全部与解析解一致（误差 < 1e-9） |

## 快速开始

```bash
# 只跑数学 demo（纯标准库，零依赖）
cd math
python3 stokes_demo.py

# 跑 MNIST（需 torch、numpy）
pip install -r requirements.txt
cd mnist
python3 mnist_demo.py

# 跑潮流计算（需 pandapower、matplotlib）
cd powerflow
python3 powerflow_demo.py
```

## 环境

- Python 3.12，CPU 即可，无需 GPU
- 依赖见 `requirements.txt`（按需安装，不用全装）

## License

MIT
