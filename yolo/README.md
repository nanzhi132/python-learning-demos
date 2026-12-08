# YOLO11n 目标检测（ONNX Runtime）

用 ONNX Runtime 在 CPU 上跑 YOLO11n，避开了 ultralytics 直接推理时的 torch/torchvision 版本冲突。

先准备模型（只需要做一次）：

```bash
pip install ultralytics
python3 export_onnx.py   # 下载 yolo11n.pt 并导出为 yolo11n.onnx
```

然后推理：

```bash
python3 yolo_onnx_demo.py
```

实测（样例图 `yolo_bus.jpg`，一辆蓝色公交车）：推理 0.48 秒，检出 5 个目标——bus 0.94，行人 0.90、0.85、0.83，左边缘半个人 0.36。

![检测结果](yolo_demo_result.png)
