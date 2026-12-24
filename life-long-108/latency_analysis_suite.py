"""
重规划成本与长尾延迟分析套件 (Latency Distribution) - 修复版
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import json
import numpy as np
from 主程序2 import Lifelong_Integration_Planner


def run_latency_analysis():
    print("🚀 正在启动 L-HTAPP 仿真并抓取底层重规划延迟数据...")

    os.makedirs("Latency_Results", exist_ok=True)

    # 使用10个智能体
    planner = Lifelong_Integration_Planner(num_agents=10)

    for step in range(1, 501):
        planner.step()
        if step % 100 == 0:
            print(f"   -> 已完成 {step}/500 步仿真，吞吐量: {planner.history_throughput[-1]}")

    df = pd.DataFrame(planner.latency_records)

    if df.empty:
        print("❌ 错误：未收集到延迟数据！")
        return

    print(f"✅ 数据采集成功！共记录 {len(df)} 次寻路/重规划事件。")

    # 保存CSV
    csv_path = "Latency_Results/Latency_Distribution_Data.csv"
    df.to_csv(csv_path, index=False)
    print(f"📁 数据已保存: {csv_path}")

    # 统计
    cache_hit_df = df[df['type'] == 'Cache Hit']
    cache_miss_df = df[df['type'] == 'Raw Compute (No Cache)']

    stats = {
        'Cache Hit': {
            'count': len(cache_hit_df),
            'mean': float(cache_hit_df['latency'].mean()) if not cache_hit_df.empty else 0,
            'median': float(cache_hit_df['latency'].median()) if not cache_hit_df.empty else 0,
            'std': float(cache_hit_df['latency'].std()) if not cache_hit_df.empty else 0,
            'p95': float(cache_hit_df['latency'].quantile(0.95)) if not cache_hit_df.empty else 0,
            'p99': float(cache_hit_df['latency'].quantile(0.99)) if not cache_hit_df.empty else 0,
            'min': float(cache_hit_df['latency'].min()) if not cache_hit_df.empty else 0,
            'max': float(cache_hit_df['latency'].max()) if not cache_hit_df.empty else 0
        },
        'Raw Compute': {
            'count': len(cache_miss_df),
            'mean': float(cache_miss_df['latency'].mean()) if not cache_miss_df.empty else 0,
            'median': float(cache_miss_df['latency'].median()) if not cache_miss_df.empty else 0,
            'std': float(cache_miss_df['latency'].std()) if not cache_miss_df.empty else 0,
            'p95': float(cache_miss_df['latency'].quantile(0.95)) if not cache_miss_df.empty else 0,
            'p99': float(cache_miss_df['latency'].quantile(0.99)) if not cache_miss_df.empty else 0,
            'min': float(cache_miss_df['latency'].min()) if not cache_miss_df.empty else 0,
            'max': float(cache_miss_df['latency'].max()) if not cache_miss_df.empty else 0
        }
    }

    with open("Latency_Results/latency_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    print("📁 统计已保存: Latency_Results/latency_stats.json")

    print("\n" + "=" * 60)
    print("📊 延迟统计 (ms)")
    print("=" * 60)
    for key, val in stats.items():
        if val['count'] > 0:
            print(f"\n{key}:")
            print(f"  样本数: {val['count']}")
            print(f"  均值: {val['mean']:.3f}")
            print(f"  中位数: {val['median']:.3f}")
            print(f"  标准差: {val['std']:.3f}")
            print(f"  P95: {val['p95']:.3f}")
            print(f"  P99: {val['p99']:.3f}")
            print(f"  最小值: {val['min']:.3f}")
            print(f"  最大值: {val['max']:.3f}")

        # ============ 图1：箱线图（修正：优化间距与文字防遮挡） ============
        print("\n📊 生成箱线图...")
        fig, ax = plt.subplots(figsize=(8, 6))

        # 使用 Seaborn 绘图
        sns.boxplot(x='type', y='latency', data=df,
                    palette={"Cache Hit": "#2ecc71", "Raw Compute (No Cache)": "#e74c3c"},
                    width=0.4, linewidth=1.5, fliersize=3, ax=ax)

        # 标题与标签
        ax.set_title('Planning Latency Distribution', fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Computational Strategy', fontsize=12)
        ax.set_ylabel('Planning Latency (ms) [Log Scale]', fontsize=12)
        ax.set_yscale('log')

        # 增加上边界以防止文字被剪切
        ax.set_ylim(bottom=min(df['latency']) * 0.8, top=df['latency'].max() * 1.5)

        ax.grid(axis='y', linestyle='--', alpha=0.6)

        # 添加统计标注（动态避让）
        for i, (key, val) in enumerate(stats.items()):
            if val['count'] > 0:
                # 确保标注在图表上方
                ax.text(i, val['max'] * 1.1, f'n={val["count"]}\nμ={val["mean"]:.3f}ms',
                        ha='center', va='bottom', fontsize=10, color='black',
                        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

        plt.tight_layout()
        boxplot_path = "Latency_Results/Latency_BoxPlot.png"
        plt.savefig(boxplot_path, dpi=300, bbox_inches='tight')  # 增加DPI以符合投稿要求
        plt.close()  # 释放内存
        print(f"📁 箱线图已保存: {boxplot_path}")
    # ============ 图2：核密度图 ============
    print("📊 生成核密度图...")

    fig2, ax2 = plt.subplots(figsize=(10, 6))

    # 过滤极端值
    if len(df) > 0:
        p99 = df['latency'].quantile(0.99)
        df_filtered = df[df['latency'] < p99]
    else:
        df_filtered = df

    if len(df_filtered) > 0 and len(df_filtered['type'].unique()) > 0:
        sns.kdeplot(data=df_filtered, x='latency', hue='type',
                    fill=True, common_norm=False, alpha=0.4,
                    palette={"Cache Hit": "#2ecc71", "Raw Compute (No Cache)": "#e74c3c"},
                    linewidth=2, ax=ax2)

        ax2.set_xscale('log')
        ax2.set_title('Latency Distribution: Cache Hit vs Raw Compute', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Planning Latency (ms) [Log Scale]', fontsize=12)
        ax2.set_ylabel('Density', fontsize=12)
        ax2.legend(title='Strategy', fontsize=10)
        ax2.grid(True, linestyle='--', alpha=0.3)

        plt.tight_layout()
        density_path = "Latency_Results/Latency_Distribution_Density.png"
        plt.savefig(density_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"📁 核密度图已保存: {density_path}")

    # ============ 图3：延迟时间序列 ============
    print("📊 生成延迟时间序列图...")

    fig3, ax3 = plt.subplots(figsize=(12, 5))

    # 按步数聚合
    df_grouped = df.groupby('step').agg({'latency': 'mean'}).reset_index()

    ax3.plot(df_grouped['step'], df_grouped['latency'],
             color='#3498db', linewidth=1.5, alpha=0.7)
    ax3.scatter(df_grouped['step'], df_grouped['latency'],
                color='#3498db', s=10, alpha=0.5)

    # 趋势线
    if len(df_grouped) > 1:
        z = np.polyfit(df_grouped['step'], df_grouped['latency'], 1)
        p = np.poly1d(z)
        ax3.plot(df_grouped['step'], p(df_grouped['step']),
                 color='#e74c3c', linewidth=2, linestyle='--', label='Trend')

    ax3.set_title('Planning Latency Over Time', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Simulation Step', fontsize=12)
    ax3.set_ylabel('Average Latency (ms)', fontsize=12)
    ax3.legend()
    ax3.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    trend_path = "Latency_Results/Latency_Trend.png"
    plt.savefig(trend_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"📁 延迟趋势图已保存: {trend_path}")

    print("\n✅ 延迟分析完成！")
    print(f"   箱线图: {boxplot_path}")
    print(f"   核密度图: {density_path}")
    print(f"   趋势图: {trend_path}")
    print(f"   统计: Latency_Results/latency_stats.json")

    return df, stats


if __name__ == "__main__":
    run_latency_analysis()