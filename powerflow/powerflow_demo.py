"""电力系统潮流计算 demo：IEEE 14 节点标准测试系统，牛顿-拉夫逊法。

工具：pandapower（内置 case14 标准数据）
输出：是否收敛、迭代次数、各节点电压幅值/相角、各支路有功/无功、
      全网发电/负荷/网损；并画节点电压幅值图。
"""
import pandapower as pp
import pandapower.networks as pn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    net = pn.case14()
    print(f"节点数: {len(net.bus)}, 支路数: {len(net.line) + len(net.trafo)}, "
          f"发电机: {len(net.gen) + len(net.sgen) + len(net.ext_grid)}")
    pp.runpp(net, algorithm="nr", numba=False)
    print(f"收敛: {net.converged}, 迭代次数: {net._ppc.get('iterations', '?')}")

    print("\n节点电压：")
    print("节点  电压幅值(pu)  相角(度)")
    for i, row in net.res_bus.iterrows():
        print(f"{i + 1:>4}  {row['vm_pu']:>10.4f}  {row['va_degree']:>10.2f}")

    print("\n支路潮流（有功 MW / 无功 Mvar，首端）：")
    print("支路  首端->末端   P(MW)    Q(Mvar)")
    for i, row in net.res_line.iterrows():
        f, t = net.line.at[i, "from_bus"], net.line.at[i, "to_bus"]
        print(f"{i + 1:>4}  {f + 1:>2} -> {t + 1:<2}  {row['p_from_mw']:>8.2f}  {row['q_from_mvar']:>8.2f}")

    p_gen = net.res_ext_grid["p_mw"].sum() + net.res_gen["p_mw"].sum()
    p_load = net.load["p_mw"].sum()
    losses = p_gen - p_load
    print(f"\n全网发电: {p_gen:.2f} MW, 负荷: {p_load:.2f} MW, 网损: {losses:.2f} MW "
          f"({losses / p_gen * 100:.2f}%)")

    # 图：节点电压幅值
    vm = net.res_bus["vm_pu"].values
    buses = [str(i + 1) for i in range(len(vm))]
    plt.figure(figsize=(10, 4))
    plt.bar(buses, vm, color="tab:blue")
    plt.axhline(1.0, color="red", linestyle="--", linewidth=1, label="1.0 pu")
    plt.ylim(0.9, 1.1)
    plt.xlabel("bus")
    plt.ylabel("voltage magnitude (pu)")
    plt.title("IEEE 14-bus voltage profile (Newton-Raphson)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("ieee14_voltage.png", dpi=120)
    print("saved ieee14_voltage.png")


if __name__ == "__main__":
    main()
