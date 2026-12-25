"""
可扩展性测试 (Scalability Benchmark)
测试不同智能体数量下的系统性能
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime
from 主程序2 import Lifelong_Integration_Planner


def run_scalability_benchmark():
    """
    测试不同智能体数量下的系统性能
    """
    print("=" * 60)
    print("🔬 可扩展性测试 (Scalability Benchmark)")
    print("=" * 60)

    # 测试不同智能体数量
    agent_counts = [5, 8, 10, 12, 15]
    steps = 500
    num_trials = 5  # 每种配置运行5次

    results = {}

    for n_agents in agent_counts:
        print(f"\n>>> 测试 {n_agents} 个智能体 (运行 {num_trials} 次)...")

        trial_results = []
        for trial in range(num_trials):
            print(f"   第 {trial + 1}/{num_trials} 次运行...", end="", flush=True)

            planner = Lifelong_Integration_Planner(
                num_agents=n_agents,
                num_walls=80,
                enable_cache=True,
                enable_breaker=True
            )

            for step in range(1, steps + 1):
                planner.step()

            final_throughput = planner.history_throughput[-1]
            trial_results.append(final_throughput)
            print(f" 吞吐量: {final_throughput}")

        # 计算统计
        mean_val = np.mean(trial_results)
        std_val = np.std(trial_results)

        results[n_agents] = {
            'trials': trial_results,
            'mean': mean_val,
            'std': std_val,
            'min': min(trial_results),
            'max': max(trial_results)
        }

        print(f"   ✅ {n_agents} Agents: 均值={mean_val:.1f} ± {std_val:.1f}")

    # 保存数据
    os.makedirs("Scalability_Results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存详细数据
    data_rows = []
    for n, stats in results.items():
        row = {'num_agents': n, 'mean': stats['mean'], 'std': stats['std'],
               'min': stats['min'], 'max': stats['max']}
        for i, val in enumerate(stats['trials']):
            row[f'trial_{i + 1}'] = val
        data_rows.append(row)

    df = pd.DataFrame(data_rows)
    df.to_csv(f"Scalability_Results/scalability_data_{ts}.csv", index=False)

    # 绘制结果
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：均值 ± 标准差
    ax1 = axes[0]
    agents = list(results.keys())
    means = [results[n]['mean'] for n in agents]
    stds = [results[n]['std'] for n in agents]

    bars = ax1.bar(agents, means, yerr=stds, capsize=5,
                   color='#3498db', edgecolor='black', linewidth=1.2)
    ax1.set_xlabel('Number of Agents', fontsize=12)
    ax1.set_ylabel('Mean Throughput (500 steps)', fontsize=12)
    ax1.set_title('Scalability: Throughput vs Agent Count', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.3)

    # --- NEW CODE: Add headroom to the Y-axis ---
    max_height = max([m + s for m, s in zip(means, stds)])
    ax1.set_ylim(0, max_height * 1.15)  # Adds 15% padding to the top
    # --------------------------------------------

    for bar, mean, std in zip(bars, means, stds):
        ax1.text(bar.get_x() + bar.get_width() / 2, mean + std + 1,
                 f'{mean:.1f}', ha='center', va='bottom', fontweight='bold')

    # 右图：每次运行的结果（散点）
    ax2 = axes[1]
    for n in agents:
        x = [n] * len(results[n]['trials'])
        y = results[n]['trials']
        ax2.scatter(x, y, alpha=0.6, s=60, color='#2ecc71', edgecolor='black')

    ax2.set_xlabel('Number of Agents', fontsize=12)
    ax2.set_ylabel('Throughput (500 steps)', fontsize=12)
    ax2.set_title('Scalability: Individual Trial Results', fontsize=13, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    img_path = f"Scalability_Results/scalability_chart_{ts}.png"
    plt.savefig(img_path, dpi=300)
    plt.show()
    print(f"\n📁 图表已保存: {img_path}")

    # 打印总结
    print("\n" + "=" * 60)
    print("📊 可扩展性测试总结")
    print("=" * 60)
    print(f"{'Agents':<10}{'Mean':<12}{'Std':<12}{'Min':<12}{'Max':<12}")
    print("-" * 55)
    for n, stats in results.items():
        print(f"{n:<10}{stats['mean']:<12.1f}{stats['std']:<12.2f}"
              f"{stats['min']:<12}{stats['max']:<12}")

    return results


if __name__ == "__main__":
    run_scalability_benchmark()