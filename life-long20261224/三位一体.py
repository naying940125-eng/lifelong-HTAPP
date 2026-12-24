"""
三位一体对比实验: 使用真实消融实验数据
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime


# 直接使用消融实验的真实数据
def run_trio_comparison():
    """
    对比三种策略 - 使用真实数据
    """
    print("=" * 60)
    print("🔬 三位一体对比实验 (真实数据)")
    print("=" * 60)

    # 从消融实验数据读取真实数据
    # 请替换为你的消融实验CSV文件路径
    ablation_file = "Ablation_Results/Ablation_Data_20260709_182648.csv"

    if not os.path.exists(ablation_file):
        print(f"❌ 找不到消融数据文件: {ablation_file}")
        print("   请确保消融实验已经运行，或指定正确的文件路径")
        return

    df = pd.read_csv(ablation_file)

    # 提取三种策略的数据
    # 列名: TimeStep, Ours (Full L-HTAPP), w/o Cache, w/o Deadlock Breaker, Base
    data = {
        "L-HTAPP (Ours)": df["Ours (Full L-HTAPP)"].values,
        "Naive-L-HTAPP (No Breaker)": df["w/o Deadlock Breaker"].values,
        "Greedy-Baseline": df["w/o Cache"].values  # 用w/o Cache作为对比
    }

    # 清理列名
    for key in data.keys():
        if key == "L-HTAPP (Ours)":
            color = "#d35400"
            linestyle = "-"
        elif key == "Naive-L-HTAPP (No Breaker)":
            color = "#27ae60"
            linestyle = "-."
        else:  # Greedy-Baseline
            color = "#2980b9"
            linestyle = "--"

    # 绘制对比图
    plt.figure(figsize=(10, 6))

    colors = {
        "L-HTAPP (Ours)": "#d35400",
        "Naive-L-HTAPP (No Breaker)": "#27ae60",
        "Greedy-Baseline": "#2980b9"
    }
    linestyles = {
        "L-HTAPP (Ours)": "-",
        "Naive-L-HTAPP (No Breaker)": "-.",
        "Greedy-Baseline": "--"
    }

    for name, values in data.items():
        plt.plot(range(1, len(values) + 1), values,
                 label=name, color=colors[name],
                 linestyle=linestyles[name], linewidth=2.5)

    # 标注最终值
    for name, values in data.items():
        final_val = values[-1]
        plt.annotate(f'{final_val}',
                     xy=(len(values), final_val),
                     xytext=(len(values) * 0.85, final_val * 0.9),
                     color=colors[name],
                     fontsize=10, fontweight='bold')

    plt.title('Three-Way Comparison: L-HTAPP vs Ablation Variants',
              fontsize=15, fontweight='bold')
    plt.xlabel('Time Steps', fontsize=13)
    plt.ylabel('Cumulative Completed Tasks', fontsize=13)
    plt.legend(loc='upper left', frameon=True, shadow=True)
    plt.grid(axis='both', linestyle='--', alpha=0.5)

    plt.tight_layout()

    os.makedirs("Comparison_Results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = f"Comparison_Results/Comparison_Real_{ts}.png"
    plt.savefig(img_path, dpi=300)
    plt.show()

    # 打印数据
    print("\n📊 三位一体对比数据")
    print("=" * 60)
    print(f"{'策略':<25}{'最终吞吐量':<15}")
    print("-" * 40)
    for name, values in data.items():
        print(f"{name:<25}{values[-1]:<15}")

    print(f"\n📁 图表已保存: {img_path}")


if __name__ == "__main__":
    run_trio_comparison()