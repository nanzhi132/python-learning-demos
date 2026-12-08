"""10 节点潮流计算示例：用 pandapower 建一个 10 节点系统并跑牛顿-拉夫逊潮流。

系统：基准容量 100 MVA，电压等级 110 kV
  1 号：平衡节点（Slack），V=1.05 pu
  2 号：PV 节点，发 50 MW，V=1.04 pu
  3-10 号：PQ 节点，带负荷
支路：13 条线路，R/X 为标幺值（Z_base = 110^2/100 = 121 ohm）
"""
import pandapower as pp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S_BASE = 100.0   # MVA
V_BASE = 110.0   # kV
Z_BASE = V_BASE ** 2 / S_BASE  # 121 ohm

# 节点数据：(节点号, 类型, 有功负荷MW, 无功负荷Mvar, 发电MW, 电压设定pu)
BUS_DATA = [
    (1, "Slack", 0, 0, None, 1.05),
    (2, "PV", 0, 0, 50, 1.04),
    (3, "PQ", 30, 10, None, None),
    (4, "PQ", 25, 8, None, None),
    (5, "PQ", 40, 15, None, None),
    (6, "PQ", 20, 6, None, None),
    (7, "PQ", 35, 12, None, None),
    (8, "PQ", 15, 5, None, None),
    (9, "PQ", 25, 9, None, None),
    (10, "PQ", 30, 11, None, None),
]

# 支路数据：(首端, 末端, R pu, X pu)
LINE_DATA = [
    (1, 2, 0.010, 0.030),
    (1, 3, 0.020, 0.060),
    (2, 4, 0.015, 0.045),
    (3, 4, 0.010, 0.030),
    (3, 5, 0.020, 0.050),
    (4, 6, 0.015, 0.040),
    (5, 6, 0.010, 0.035),
    (5, 7, 0.020, 0.060),
    (6, 8, 0.015, 0.050),
    (7, 9, 0.020, 0.055),
    (8, 10, 0.010, 0.040),
    (9, 10, 0.015, 0.045),
    (4, 7, 0.025, 0.070),
]


def main():
    net = pp.create_empty_network()
    bus_idx = {}
    for num, typ, p_load, q_load, p_gen, vm in BUS_DATA:
        b = pp.create_bus(net, vn_kv=V_BASE, name=f"Bus {num}")
        bus_idx[num] = b
        if typ == "Slack":
            pp.create_ext_grid(net, bus=b, vm_pu=vm, name="Slack")
        elif typ == "PV":
            pp.create_gen(net, bus=b, p_mw=p_gen, vm_pu=vm, name="Gen 2")
        if p_load:
            pp.create_load(net, bus=b, p_mw=p_load, q_mvar=q_load, name=f"Load {num}")

    for f, t, r_pu, x_pu in LINE_DATA:
        pp.create_line_from_parameters(
            net, from_bus=bus_idx[f], to_bus=bus_idx[t], length_km=1,
            r_ohm_per_km=r_pu * Z_BASE, x_ohm_per_km=x_pu * Z_BASE,
            c_nf_per_km=0, max_i_ka=1.0, name=f"Line {f}-{t}")

    pp.runpp(net, algorithm="nr", numba=False)
    print(f"节点数: {len(net.bus)}, 支路数: {len(net.line)}")
    print(f"收敛: {net.converged}")

    print("\n节点电压：")
    print("节点  类型   电压幅值(pu)  相角(度)")
    for i, row in net.res_bus.iterrows():
        typ = BUS_DATA[i][1]
        print(f"{i + 1:>4}  {typ:<6}  {row['vm_pu']:>10.4f}  {row['va_degree']:>10.2f}")

    print("\n支路潮流（首端有功 MW / 无功 Mvar）：")
    for i, row in net.res_line.iterrows():
        f, t = net.line.at[i, "from_bus"], net.line.at[i, "to_bus"]
        print(f"{f + 1:>2} -> {t + 1:<2}  {row['p_from_mw']:>8.2f}  {row['q_from_mvar']:>8.2f}")

    p_gen = net.res_ext_grid["p_mw"].sum() + net.res_gen["p_mw"].sum()
    p_load = net.load["p_mw"].sum()
    print(f"\n全网发电: {p_gen:.2f} MW, 负荷: {p_load:.2f} MW, "
          f"网损: {p_gen - p_load:.2f} MW ({(p_gen - p_load) / p_gen * 100:.2f}%)")

    vm = net.res_bus["vm_pu"].values
    plt.figure(figsize=(10, 4))
    plt.bar([str(i + 1) for i in range(len(vm))], vm, color="tab:blue")
    plt.axhline(1.0, color="red", linestyle="--", linewidth=1, label="1.0 pu")
    plt.ylim(0.9, 1.1)
    plt.xlabel("bus")
    plt.ylabel("voltage magnitude (pu)")
    plt.title("10-bus example voltage profile (Newton-Raphson)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("bus10_voltage.png", dpi=120)
    print("saved bus10_voltage.png")


if __name__ == "__main__":
    main()
