"""
长期稳定性测试 - 验证系统在长时间运行下是否出现性能衰退
"""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from datetime import datetime
from 主程序2 import Lifelong_Integration_Planner


def run_long_term_stability_test():
    """运行2000步，观察系统长期表现"""
    print("🔄 启动长期稳定性测试 (2000步)...")

    os.makedirs("Stability_Results", exist_ok=True)

    # 测试三种智能体数量
    agent_configs = [20, 50, 80]
    results = {}

    for n in agent_configs:
        print(f"\n>>> 测试 {n} 个智能体...")
        planner = Lifelong_Integration_Planner(num_agents=n)

        # 运行2000步
        for step in range(1, 2001):
            planner.step()
            if step % 500 == 0:
                print(f"   已完成 {step}/2000 步")

        results[n] = planner.history_throughput

    # 绘制长期趋势图
    plt.figure(figsize=(12, 6))
    colors = {20: '#3498db', 50: '#e67e22', 80: '#2ecc71'}

    for n, data in results.items():
        plt.plot(range(1, 2001), data, label=f'{n} Agents',
                 color=colors[n], linewidth=2)

    plt.title('Long-Term Stability Test (2000 Steps)', fontsize=14, fontweight='bold')
    plt.xlabel('Simulation Steps', fontsize=12)
    plt.ylabel('Cumulative Throughput', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f"Stability_Results/Long_Term_Stability_{timestamp}.png", dpi=300)
    plt.show()

    # 计算每500步的吞吐量增长率
    growth_rates = {}
    for n, data in results.items():
        segments = [data[i:i + 500] for i in range(0, 2000, 500)]
        rates = [(seg[-1] - seg[0]) / 500 for seg in segments]
        growth_rates[n] = rates
        print(f"\n{n} Agents 每500步增长率: {[round(r, 2) for r in rates]}")

    print("✅ 长期稳定性测试完成！")


if __name__ == "__main__":
    run_long_term_stability_test()