import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 假设 df 已加载
df = pd.read_csv('Robustness_Results/density_stats.csv')

plt.figure(figsize=(8, 6))

x = np.arange(len(df))
width = 0.5 # 稍微调窄一点柱子，增加间距

bars = plt.bar(x, df['Mean_Throughput'], width,
               yerr=df['Std_Dev'],
               capsize=5,
               color=['#3498db', '#2ecc71', '#e74c3c'],
               edgecolor='black', linewidth=1.2)

# 【核心修复】动态计算 Y 轴上限，防止标注顶到天花板
max_y = (df['Mean_Throughput'] + df['Std_Dev']).max()
plt.ylim(0, max_y * 1.2)

plt.title('Performance vs. Environment Complexity', fontweight='bold', fontsize=14, pad=15)
plt.xlabel('Obstacle Density (%)', fontsize=12)
plt.ylabel('Cumulative Throughput', fontsize=12)
plt.xticks(x, df['Wall_Density'].astype(str) + '%') # 确保标签清晰

# 【核心修复】修改标注格式，强制保持在一行
for bar, mean, std in zip(bars, df['Mean_Throughput'], df['Std_Dev']):
    height = bar.get_height()
    # 将原来的 \n 改为空格，或者直接使用 f'{mean:.1f} ± {std:.1f}'
    label_text = f'{mean:.1f} ± {std:.1f}'

    plt.text(bar.get_x() + bar.get_width() / 2., height + std + (max_y * 0.02),
             label_text,
             ha='center', va='bottom', fontsize=9,  # 稍微调小字号防止溢出
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

plt.savefig("Robustness_Results/density_chart_with_errorbars.png", dpi=300, bbox_inches='tight')
plt.show()