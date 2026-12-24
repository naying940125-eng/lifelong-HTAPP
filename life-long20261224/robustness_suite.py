import numpy as np
import csv
import os
import matplotlib.pyplot as plt
from 主程序2 import Lifelong_Integration_Planner


def run_robustness_test():
    densities = [0.05, 0.10, 0.20]
    results = {}

    os.makedirs("Robustness_Results", exist_ok=True)

    # 存储所有原始数据以便计算标准差
    all_raw_data = {d: [] for d in densities}

    for d in densities:
        num_walls = int(900 * d)
        print(f"🌲 正在测试障碍物密度 {d * 100}% (墙体数: {num_walls})...")

        # 10次独立运行取统计
        throughput_trials = []
        for trial in range(10):
            print(f"   -> 第 {trial + 1}/10 次运行...")
            planner = Lifelong_Integration_Planner(num_agents=50, num_walls=num_walls)
            for _ in range(500):
                planner.step()
            throughput_trials.append(planner.history_throughput[-1])

        # 保存原始数据
        all_raw_data[d] = throughput_trials

        # 计算均值和标准差
        mean_val = np.mean(throughput_trials)
        std_val = np.std(throughput_trials)
        results[d] = (mean_val, std_val)

    # 保存详细统计（包含标准差）
    stats_path = "Robustness_Results/density_stats.csv"
    with open(stats_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Wall_Density", "Mean_Throughput", "Std_Dev"])
        for d, (mean_val, std_val) in results.items():
            writer.writerow([d * 100, mean_val, std_val])

    # 保存原始数据供后续分析
    raw_path = "Robustness_Results/density_raw_data.csv"
    with open(raw_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Density", "Trial1", "Trial2", "Trial3", "Trial4", "Trial5",
                         "Trial6", "Trial7", "Trial8", "Trial9", "Trial10"])
        for d, trials in all_raw_data.items():
            writer.writerow([d * 100] + trials)

    print("✅ 鲁棒性测试完成！数据已保存至 Robustness_Results/")

    # ==================== 【新增】自动可视化模块 ====================
    print("📊 正在生成鲁棒性柱状误差棒图...")

    fig, ax = plt.subplots(figsize=(8, 6))
    x = np.arange(len(densities))
    width = 0.5

    mean_vals = [results[d][0] for d in densities]
    std_vals = [results[d][1] for d in densities]
    density_labels = [f"{int(d * 100)}%" for d in densities]

    # 绘制带误差棒的柱状图
    bars = ax.bar(x, mean_vals, width,
                  yerr=std_vals,
                  capsize=5,
                  color=['#3498db', '#2ecc71', '#e74c3c'],
                  edgecolor='black', linewidth=1.2)

    # 动态计算 Y 轴上限，防止标注顶到天花板
    max_y = max([m + s for m, s in zip(mean_vals, std_vals)])
    ax.set_ylim(0, max_y * 1.2)

    ax.set_title('Performance vs. Environment Complexity', fontweight='bold', fontsize=14, pad=15)
    ax.set_xlabel('Obstacle Density (%)', fontsize=12)
    ax.set_ylabel('Cumulative Throughput', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(density_labels)

    # 在柱子上方动态添加数值文本标注 (Mean ± Std)
    for bar, mean, std in zip(bars, mean_vals, std_vals):
        height = bar.get_height()
        label_text = f'{mean:.1f} ± {std:.1f}'
        ax.text(bar.get_x() + bar.get_width() / 2., height + std + (max_y * 0.02),
                label_text,
                ha='center', va='bottom', fontsize=9,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))

    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

    chart_path = "Robustness_Results/density_chart_with_errorbars.png"
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"📁 可视化图表已自动保存至: {chart_path}")


if __name__ == "__main__":
    run_robustness_test()