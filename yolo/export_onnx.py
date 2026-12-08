"""把 YOLO11n 导出为 ONNX，供 yolo_onnx_demo.py 使用（只需要跑一次）。"""
from ultralytics import YOLO

YOLO("yolo11n.pt").export(format="onnx")
print("saved yolo11n.onnx")
