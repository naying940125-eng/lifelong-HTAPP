"""
L-HTAPP 消融实验套件 (修复版 - 多轮独立运行取均值，防止 Cherry-picking)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime
from 主程序2 import Lifelong_Integration_Planner


def run_ablation_study(num_agents=10, steps=500, num_trials=5):
    print("=" * 60)
    print("🔬 L-HTAPP 严格消融实验 (5次独立运行取平均)")
    print("=" * 60)
    print(f"   智能体数: {num_agents}")
    print(f"   运行步数: {steps}")
    print(f"   重复次数: {num_trials} (取平均以保证学术严谨性)")
    print("=" * 60)

    # 定义四个消融变体
    variants = {
        "Ours (Full L-HTAPP)": {"cache": True, "breaker": True},
        "w/o Cache": {"cache": False, "breaker": True},
        "w/o Deadlock Breaker": {"cache": True, "breaker": False},
        "Base (No Cache, No Breaker)": {"cache": False, "breaker": False}
    }

    results_throughput = {}
    final_stats_summary = {}

    for name, config in variants.items():
        print(f"\n>>> 正在压测变体: {name}")
        trial_throughputs = []
        final_scores = []

        for trial in range(num_trials):
            planner = Lifelong_Integration_Planner(
                num_agents=num_agents,
                num_walls=80,
                enable_cache=config['cache'],
                enable_breaker=config['breaker']
            )
            for step in range(1, steps + 1):
                planner.step()

            trial_throughputs.append(planner.history_throughput)
            final_scores.append(planner.history_throughput[-1])
            print(f"    Trial {trial + 1}: 最终吞吐量 = {planner.history_throughput[-1]}")

        # 计算该变体多次运行在各个时间步的均值曲线
        avg_throughput = np.mean(trial_throughputs, axis=0)
        results_throughput[name] = avg_throughput

        # 记录最终吞吐量的统计均值与标准差
        mean_final = np.mean(final_scores)
        std_final = np.std(final_scores)
        final_stats_summary[name] = (mean_final, std_final)
        print(f"   ✅ {name} 平均吞吐量: {mean_final:.1f} ± {std_final:.1f}")

    # 保存数据
    os.makedirs("Ablation_Results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    df = pd.DataFrame(results_throughput)
    df.index.name = 'TimeStep'
    csv_path = f"Ablation_Results/Ablation_Data_Avg_{ts}.csv"
    df.to_csv(csv_path)
    print(f"\n📁 消融实验均值数据已保存: {csv_path}")

    # 绘制高质量消融曲线
    plt.figure(figsize=(10, 6))
    colors = {
        "Ours (Full L-HTAPP)": "#d35400",
        "w/o Cache": "#2980b9",
        "w/o Deadlock Breaker": "#27ae60",
        "Base (No Cache, No Breaker)": "#7f8c8d"
    }
    linestyles = {
        "Ours (Full L-HTAPP)": "-",
        "w/o Cache": "--",
        "w/o Deadlock Breaker": "-.",
        "Base (No Cache, No Breaker)": ":"
    }

    for name, throughput in results_throughput.items():
        mean_val, std_val = final_stats_summary[name]
        plt.plot(range(1, steps + 1), throughput,
                 label=f"{name} (Avg: {mean_val:.1f})",
                 color=colors[name], linestyle=linestyles[name], linewidth=2.5)

    plt.title(f'Ablation Study: Component Contributions (Agents={num_agents}, Avg of {num_trials} trials)',
              fontsize=14, fontweight='bold')
    plt.xlabel('Simulation Steps', fontsize=12)
    plt.ylabel('Cumulative Task Throughput', fontsize=12)
    plt.legend(loc='upper left', frameon=True, shadow=True)
    plt.grid(axis='both', linestyle='--', alpha=0.5)

    plt.tight_layout()
    img_path = f"Ablation_Results/Ablation_Curve_Avg_{ts}.png"
    plt.savefig(img_path, dpi=300)
    plt.show()
    print(f"📁 高清消融图表已保存: {img_path}")

    # 打印总结报告
    print("\n" + "=" * 60)
    print("📊 消融实验均值总结")
    print("=" * 60)
    print(f"{'配置名称':<30}{'平均吞吐量 (Mean ± Std)':<25}")
    print("-" * 55)
    for name, (m, s) in final_stats_summary.items():
        print(f"{name:<30}{m:.1f} ± {s:.2f}")

    return results_throughput, final_stats_summary


if __name__ == "__main__":
    run_ablation_study(num_agents=10, steps=500, num_trials=5)