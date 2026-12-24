"""
generate_remaining_figures.py
Generates updated Fig. 3, Fig. 4 (non-overlapping linestyles),
Fig. 5, Fig. 6, Fig. 9, Fig. 10, and Table 2 statistics using l_htapp_core.py.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from l_htapp_core import LHTAPPPlanner

OUT_DIR = "Revision_Results"
os.makedirs(OUT_DIR, exist_ok=True)


def run_all():
    # 1. Integrated throughput + Fine-grained Latency (N=10, 500 steps, seed=42)
    p = LHTAPPPlanner(num_agents=10, seed=42)
    for _ in range(500):
        p.step()

    s = p.get_summary()
    df_lat = pd.DataFrame(p.latency_records)
    hits = df_lat[df_lat['type'] == 'Cache Hit']['latency']
    misses = df_lat[df_lat['type'] == 'Raw Compute']['latency']
    all_l = df_lat['latency']

    print("=" * 65)
    print("[Updated Fig. 3 & Table 2] Integrated Run (N=10, 500 steps, seed=42)")
    print("=" * 65)
    print(f"Terminal Throughput: {s['throughput']} tasks ({s['throughput']/500:.3f} tasks/step)")
    print(f"Total Queries: {len(df_lat)} | Cache Hits: {len(hits)} ({len(hits)/len(df_lat)*100:.1f}%) | Raw Compute: {len(misses)}")
    print(f"V/E Collisions: {s['vertex_collisions']}/{s['edge_swap_collisions']}")
    for label, ser in [("Cache Hit", hits), ("Raw Compute", misses), ("Overall", all_l)]:
        print(f"  {label:<12}: count={len(ser):4d}, mean={ser.mean():.4f} ms, "
              f"median={ser.median():.4f} ms, P95={ser.quantile(0.95):.4f} ms, P99={ser.quantile(0.99):.4f} ms")

    # Fig. 3: Integrated Throughput
    plt.figure(figsize=(8.5, 5))
    plt.plot(range(1, 501), p.history_throughput, color='#27ae60', linewidth=2.4)
    plt.title("L-HTAPP Throughput: 10 Agents, 500 Steps", fontweight='bold')
    plt.xlabel("Simulation Steps")
    plt.ylabel("Cumulative Completed Tasks")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_integrated_revised.png"), dpi=300)
    plt.close()

    # Fig. 5: Box Plot (Log Scale, filter >0 for log)
    df_pos = df_lat[df_lat['latency'] > 0].copy()
    plt.figure(figsize=(7.5, 5.2))
    sns.boxplot(
        x='type', y='latency', hue='type', data=df_pos,
        order=['Raw Compute', 'Cache Hit'],
        palette={'Raw Compute': '#e74c3c', 'Cache Hit': '#2ecc71'},
        width=0.4, linewidth=1.4, fliersize=2.5, legend=False
    )
    plt.yscale('log')
    plt.title("Planning Latency Distribution", fontweight='bold')
    plt.xlabel("Computational Strategy")
    plt.ylabel("Planning Latency (ms) [Log Scale]")
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_latency_box_revised.png"), dpi=300)
    plt.close()

    # Fig. 6: KDE Density Plot
    plt.figure(figsize=(8, 5.2))
    sns.kdeplot(
        data=df_pos, x='latency', hue='type',
        fill=True, common_norm=False, alpha=0.4, log_scale=True,
        palette={'Raw Compute': '#e74c3c', 'Cache Hit': '#2ecc71'}, linewidth=2
    )
    plt.title("Latency Distribution: Cache Hit vs Raw Compute", fontweight='bold')
    plt.xlabel("Planning Latency (ms) [Log Scale]")
    plt.ylabel("Density")
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_latency_density_revised.png"), dpi=300)
    plt.close()

    # Fig. 9: Latency Over Time
    df_step = df_lat.groupby('step')['latency'].mean().reset_index()
    plt.figure(figsize=(10, 4.2))
    plt.plot(df_step['step'], df_step['latency'], color='#3498db', linewidth=1.2, alpha=0.75)
    z = np.polyfit(df_step['step'], df_step['latency'], 1)
    plt.plot(df_step['step'], np.poly1d(z)(df_step['step']),
             color='#e74c3c', linestyle='--', linewidth=2, label='Linear Trend')
    plt.title("Planning Latency Stability Over 500 Steps", fontweight='bold')
    plt.xlabel("Simulation Step")
    plt.ylabel("Average Query Latency (ms)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_latency_trend_revised.png"), dpi=300)
    plt.close()

    # 2. Redraw Fig. 4 (Ablation) with distinct solid/dashed styles so overlapping curves are both visible
    variants = [
        ("Full L-HTAPP",          dict(enable_cache=True,  enable_breaker=True,  enable_tabu=True),  "#d35400", "-",  3.0),
        ("w/o Cache",             dict(enable_cache=False, enable_breaker=True,  enable_tabu=True),  "#2980b9", "--", 2.2),
        ("w/o Deadlock-Breaker",  dict(enable_cache=True,  enable_breaker=False, enable_tabu=True),  "#27ae60", "-",  3.0),
        ("Base (No Opt.)",        dict(enable_cache=False, enable_breaker=False, enable_tabu=False), "#7f8c8d", ":",  2.4),
    ]
    plt.figure(figsize=(9, 5.5))
    for name, cfg, col, ls, lw in variants:
        curves = []
        for t in range(5):
            pl = LHTAPPPlanner(num_agents=10, seed=100 + t, **cfg)
            for _ in range(500):
                pl.step()
            curves.append(pl.history_throughput)
        avg_c = np.mean(curves, axis=0)
        plt.plot(range(1, 501), avg_c, color=col, linestyle=ls, linewidth=lw,
                 label=f"{name} (Avg: {avg_c[-1]:.1f})")
    plt.title("Ablation Study: Component Contributions (10 Agents, 5-Trial Avg)", fontweight='bold')
    plt.xlabel("Simulation Steps")
    plt.ylabel("Cumulative Task Throughput")
    plt.legend(loc='upper left', frameon=True)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_ablation_revised.png"), dpi=300)
    plt.close()

    # 3. Redraw Fig. 10 (Scalability N=5..15)
    agents_list = [5, 8, 10, 12, 15]
    all_trials = {}
    for n in agents_list:
        all_trials[n] = []
        for t in range(5):
            pl = LHTAPPPlanner(num_agents=n, seed=400 + t)
            for _ in range(500):
                pl.step()
            all_trials[n].append(pl.get_summary()['throughput'])

    means = [np.mean(all_trials[n]) for n in agents_list]
    stds = [np.std(all_trials[n]) for n in agents_list]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    bars = ax1.bar(agents_list, means, yerr=stds, capsize=5, color='#3498db', edgecolor='black')
    max_h = max(m + sd for m, sd in zip(means, stds))
    ax1.set_ylim(0, max_h * 1.18)
    ax1.set_xlabel("Number of Agents")
    ax1.set_ylabel("Mean Throughput (500 Steps)")
    ax1.set_title("Scalability: Throughput vs Agent Count", fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    for bar, m, sd in zip(bars, means, stds):
        ax1.text(bar.get_x() + bar.get_width() / 2, m + sd + 15, f"{m:.1f}",
                 ha='center', va='bottom', fontweight='bold', fontsize=9)

    for n in agents_list:
        ax2.scatter([n] * len(all_trials[n]), all_trials[n], s=60, alpha=0.7,
                    color='#2ecc71', edgecolor='black')
    ax2.set_xlabel("Number of Agents")
    ax2.set_ylabel("Throughput (500 Steps)")
    ax2.set_title("Scalability: Individual Trial Results", fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_scalability_revised.png"), dpi=300)
    plt.close()
    print("\nSaved remaining revised figures to ./Revision_Results/")


if __name__ == "__main__":
    run_all()