#!/usr/bin/env python3
"""云服务器小程序演示 2：接续曲线积分报告第 2、4 节
1) 格林公式验证：C 为单位圆 x^2+y^2=1（逆时针），算 ∮_C (-y dx + x dy)
   直接参数化积分 = 2π；格林公式化为二重积分 ∬(∂Q/∂x-∂P/∂y)dA = ∬2 dA = 2π
2) 高斯公式验证：F=(x,y,z)，单位球面 S（外侧）通量 ∯_S F·dS
   球面参数化：F·n = 1，面积 4π，通量 = 4π；高斯公式化为三重积分 ∭3 dV = 3*(4π/3) = 4π
"""
import math

def simpson(f, a, b, n=10000):
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        s += (4 if i % 2 == 1 else 2) * f(a + i * h)
    return s * h / 3

print("=== 云服务器小程序演示 2：格林公式 + 高斯公式 ===")
# 1) Green
# x=cos t, y=sin t; -y dx + x dy = sin^2 t + cos^2 t = 1
g = lambda t: (-math.sin(t))*(-math.sin(t)) + math.cos(t)*math.cos(t)
num_green = simpson(g, 0, 2*math.pi)
print("1) 格林公式：∮_C (-y dx + x dy)，C: 单位圆逆时针")
print(f"   数值线积分: {num_green:.10f}")
print(f"   解析 2π    : {2*math.pi:.10f}")
print(f"   格林化二重积分 2×面积: {2*math.pi*1**2:.10f}")
print(f"   差值: {abs(num_green-2*math.pi):.2e}")
print()
# 2) Gauss: flux = ∫_0^{2π}∫_0^π 1 * sinθ dθ dφ = 4π
h = lambda th: math.sin(th)
num_theta = simpson(h, 0, math.pi)
num_gauss = 2*math.pi * num_theta
print("2) 高斯公式：F=(x,y,z)，单位球面外侧通量")
print(f"   数值曲面积分: {num_gauss:.10f}")
print(f"   解析 4π      : {4*math.pi:.10f}")
print(f"   高斯化三重积分 3×体积: {3*(4*math.pi/3):.10f}")
print(f"   差值: {abs(num_gauss-4*math.pi):.2e}")
print()
print("=== 运行完成 ===")
