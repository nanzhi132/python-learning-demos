# 电力系统潮流计算（pandapower，牛顿-拉夫逊法）

```bash
python3 powerflow_demo.py   # IEEE 14 节点标准测试系统
python3 powerflow_10bus.py  # 自建 10 节点系统（基准 100 MVA / 110 kV）
```

实测：

- **IEEE 14 节点**：3 次迭代收敛；发电 272.39 MW，负荷 259.00 MW，网损 13.39 MW（4.92%）；电压最高 1.09 pu（8 号节点），最低 1.01 pu（3 号节点）。
- **10 节点系统**：收敛；发电 228.11 MW，负荷 220.00 MW，网损 8.11 MW（3.56%）；末端 10 号节点电压 0.9618 pu，为全网最低。

![IEEE 14 节点电压](ieee14_voltage.png)
![10 节点电压](bus10_voltage.png)
