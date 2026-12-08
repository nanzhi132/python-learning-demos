#!/usr/bin/env python3
"""云服务器小程序演示 3：斯托克斯公式验证（接续第 8 章第 4 节）

斯托克斯公式：∮_C F·dr = ∬_S (∇×F)·dS
取 F = (-y, x, 0)，则 ∇×F = (0, 0, 2)。
曲面 S 取上半球面 x^2+y^2+z^2=1 (z>=0)，边界 C 为 xy 平面上的单位圆（逆时针，
从上方看，与上半球面外法向符合右手定则）。

左端（环量）：x=cos t, y=sin t, z=0，F·r' = sin^2 t + cos^2 t = 1，
  ∮_C F·dr = ∫_0^{2π} 1 dt = 2π。
右端（旋度通量）：球面参数化下 (∇×F)·n = 2z = 2cosθ，dS = sinθ dθ dφ，
  ∬_S 2cosθ·sinθ dθ dφ = 2π。
"""
import math


def simpson(f, a, b, n=10000):
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        s += (4 if i % 2 == 1 else 2) * f(a + i * h)
    return s * h / 3


print("=== 云服务器小程序演示 3：斯托克斯公式 ===")
# 1) 左端：环量
circ = simpson(lambda t: math.sin(t) ** 2 + math.cos(t) ** 2, 0, 2 * math.pi)
print("1) 环量 ∮_C F·dr，F=(-y, x, 0)，C: 单位圆逆时针")
print(f"   数值环量: {circ:.10f}")
print(f"   解析 2π  : {2 * math.pi:.10f}")
print(f"   差值: {abs(circ - 2 * math.pi):.2e}")
print()
# 2) 右端：旋度通量，先对 θ 积分，再乘 φ 的 2π
inner = simpson(lambda th: 2 * math.cos(th) * math.sin(th), 0, math.pi / 2)
flux = 2 * math.pi * inner
print("2) 旋度通量 ∬_S (∇×F)·dS，S: 上半球面，∇×F=(0,0,2)")
print(f"   数值通量: {flux:.10f}")
print(f"   解析 2π  : {2 * math.pi:.10f}")
print(f"   差值: {abs(flux - 2 * math.pi):.2e}")
print()
print(f"   左右两端差值: {abs(circ - flux):.2e}")
print()
print("注：这个例子和格林演示用的是同一条边界曲线，但曲面换成了上半球面——")
print("斯托克斯公式在平面曲面时就退化为格林公式。")
print()
print("=== 运行完成 ===")
