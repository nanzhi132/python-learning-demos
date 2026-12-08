#!/usr/bin/env python3
"""云服务器小程序演示：结合刚做的曲线积分报告，算讲义例 2
例 2：求 ∫_L y ds，L 为抛物线 y^2 = x 上从 A(0,0) 到 B(1,-1) 的一段弧
参数化：x = t^2, y = t，ds = sqrt((2t)^2 + 1) dt
第一类曲线积分与方向无关，取 t 从 -1 到 0 计算。
解析结果：-(5*sqrt(5) - 1) / 12
"""
import math
import os
import platform
import random
import sys
import time

print("=== 云服务器小程序演示 ===")
print(f"系统: {platform.system()} {platform.release()} ({platform.machine()})")
print(f"Python: {sys.version.split()[0]}")
print(f"CPU 核数: {os.cpu_count()}")
print(f"主机名: {platform.node()}")
print()

# 1) 第一类曲线积分：数值积分（辛普森法）+ 解析解
def f(t):
    return t * math.sqrt(4 * t * t + 1)

a, b, n = -1.0, 0.0, 10000  # n 必须为偶数
h = (b - a) / n
s = f(a) + f(b)
for i in range(1, n):
    s += (4 if i % 2 == 1 else 2) * f(a + i * h)
numeric = s * h / 3
analytic = -(5 * math.sqrt(5) - 1) / 12

print("1) 讲义例 2：∫_L y ds，L: y^2 = x，A(0,0) -> B(1,-1)")
print(f"   数值积分（辛普森，n={n}）: {numeric:.10f}")
print(f"   解析解 -(5√5-1)/12      : {analytic:.10f}")
print(f"   两者差值                : {abs(numeric - analytic):.2e}")
print()

# 2) 蒙特卡洛估算圆周率
random.seed(20261109)
n_points = 200000
inside = 0
start = time.time()
for _ in range(n_points):
    x, y = random.random(), random.random()
    if x * x + y * y <= 1:
        inside += 1
pi_est = 4 * inside / n_points
elapsed = time.time() - start

print("2) 蒙特卡洛估算圆周率（20 万个随机点）")
print(f"   估算值 π ≈ {pi_est:.6f}，真实值 π = {math.pi:.6f}")
print(f"   误差: {abs(pi_est - math.pi):.6f}，用时 {elapsed:.3f} 秒")
print()
print("=== 运行完成 ===")
