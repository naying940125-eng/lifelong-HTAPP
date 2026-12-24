"""
run_revision_experiments.py
One-click experiment suite generating all quantitative data & figures
required for the Discover Computing Major Revision.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from l_htapp_core import (
    LHTAPPPlanner,
    PrioritizedPlanningLifelong,
    create_warehouse_env
)

OUT_DIR = "Revision_Results"
os.makedirs(OUT_DIR, exist_ok=True)


def exp1_ablation_fairness_collisions(num_agents=10, steps=500, num_trials=5):
    print("\n" + "=" * 70)
    print("[Exp 1] Ablation Study + Collisions + Task Fairness + Tabu Effect")
    print("=" * 70)

    variants = {
        "Full L-HTAPP":           dict(enable_cache=True,  enable_breaker=True,  enable_tabu=True),
        "w/o Tabu (Breaker Only)": dict(enable_cache=True, enable_breaker=True,  enable_tabu=False),
        "w/o Cache":              dict(enable_cache=False, enable_breaker=True,  enable_tabu=True),
        "w/o Deadlock-Breaker":   dict(enable_cache=True,  enable_breaker=False, enable_tabu=True),
        "Base (No Opt.)":         dict(enable_cache=False, enable_breaker=False, enable_tabu=False),
    }

    rows = []
    curves = {}
    for name, cfg in variants.items():
        trial_stats = []
        trial_curves = []
        for t in range(num_trials):
            p = LHTAPPPlanner(num_agents=num_agents, seed=100 + t, **cfg)
            for _ in range(steps):
                p.step()
            trial_stats.append(p.get_summary())
            trial_curves.append(p.history_throughput)

        curves[name] = np.mean(trial_curves, axis=0)
        row = {
            'Variant': name,
            'Throughput_Mean': np.mean([s['throughput'] for s in trial_stats]),
            'Throughput_Std': np.std([s['throughput'] for s in trial_stats]),
            'HitRate_%': np.mean([s['hit_rate'] * 100 for s in trial_stats]),
            'Mean_Latency_ms': np.mean([s['mean_latency_ms'] for s in trial_stats]),
            'P99_Latency_ms': np.mean([s['p99_latency_ms'] for s in trial_stats]),
            'Breaker_Triggers': np.mean([s['breaker_triggers'] for s in trial_stats]),
            'Immed_Reassigns': np.mean([s['immediate_reassigns'] for s in trial_stats]),
            'Jain_Fairness': np.mean([s['agent_fairness_jain'] for s in trial_stats]),
            'Mean_Wait_Steps': np.mean([s['mean_task_wait'] for s in trial_stats]),
            'Max_Wait_Steps': np.max([s['max_task_wait'] for s in trial_stats]),
            'Vertex_Collisions': int(np.sum([s['vertex_collisions'] for s in trial_stats])),
            'Edge_Collisions': int(np.sum([s['edge_swap_collisions'] for s in trial_stats])),
            'Kinematic_Violations': int(np.sum([s['kinematic_violations'] for s in trial_stats])),
        }
        rows.append(row)
        print(f"  {name:<24} | Thr={row['Throughput_Mean']:.1f}±{row['Throughput_Std']:.1f} "
              f"| Hit={row['HitRate_%']:.1f}% | Lat={row['Mean_Latency_ms']:.3f}ms "
              f"| Jain={row['Jain_Fairness']:.3f} | Reassign={row['Immed_Reassigns']:.1f} "
              f"| V/E Coll={row['Vertex_Collisions']}/{row['Edge_Collisions']}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "exp1_ablation_fairness_collisions.csv"), index=False)

    # Plot ablation curves
    plt.figure(figsize=(9, 5.5))
    for name in ["Full L-HTAPP", "w/o Cache", "w/o Deadlock-Breaker", "Base (No Opt.)"]:
        plt.plot(range(1, steps + 1), curves[name], linewidth=2.2, label=name)
    plt.title(f"Ablation Study ({num_agents} Agents, {num_trials}-Trial Average)", fontweight='bold')
    plt.xlabel("Simulation Steps")
    plt.ylabel("Cumulative Completed Tasks")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_ablation_revised.png"), dpi=300)
    plt.close()
    return df


def exp2_real_baselines_benchmark(num_agents=10, steps=500, num_trials=5):
    print("\n" + "=" * 70)
    print("[Exp 2] Empirical Benchmark: L-HTAPP vs Prioritized Planning vs RH-Greedy A*")
    print("=" * 70)

    algos = ["L-HTAPP (Ours)", "Prioritized Planning (STA*)", "RH-Greedy A*"]
    stats_map = {a: [] for a in algos}
    curves_map = {a: [] for a in algos}

    for t in range(num_trials):
        seed = 200 + t
        env = create_warehouse_env(size=30, num_agents=num_agents, seed=seed)

        p_ours = LHTAPPPlanner(num_agents=num_agents, enable_cache=True, enable_breaker=True,
                               enable_tabu=True, seed=seed, env=env)
        p_pp = PrioritizedPlanningLifelong(num_agents=num_agents, seed=seed, env=env)
        p_greedy = LHTAPPPlanner(num_agents=num_agents, enable_cache=False, enable_breaker=False,
                                 enable_tabu=False, seed=seed, env=env)

        for _ in range(steps):
            p_ours.step()
            p_pp.step()
            p_greedy.step()

        for name, pl in zip(algos, [p_ours, p_pp, p_greedy]):
            stats_map[name].append(pl.get_summary())
            curves_map[name].append(pl.history_throughput)

    rows = []
    for name in algos:
        st = stats_map[name]
        row = {
            'Algorithm': name,
            'Throughput_Mean': np.mean([s['throughput'] for s in st]),
            'Throughput_Std': np.std([s['throughput'] for s in st]),
            'Mean_Latency_ms': np.mean([s['mean_latency_ms'] for s in st]),
            'P99_Latency_ms': np.mean([s['p99_latency_ms'] for s in st]),
            'Jain_Fairness': np.mean([s['agent_fairness_jain'] for s in st]),
            'Vertex_Collisions': int(np.sum([s['vertex_collisions'] for s in st])),
            'Edge_Collisions': int(np.sum([s['edge_swap_collisions'] for s in st])),
        }
        rows.append(row)
        print(f"  {name:<28} | Thr={row['Throughput_Mean']:.1f}±{row['Throughput_Std']:.1f} "
              f"| MeanLat={row['Mean_Latency_ms']:.3f}ms | P99={row['P99_Latency_ms']:.3f}ms "
              f"| V/E Coll={row['Vertex_Collisions']}/{row['Edge_Collisions']}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "exp2_real_baselines.csv"), index=False)

    plt.figure(figsize=(9, 5.5))
    styles = [("#e74c3c", "-"), ("#2980b9", "--"), ("#7f8c8d", "-.")]
    for name, (col, ls) in zip(algos, styles):
        mean_curve = np.mean(curves_map[name], axis=0)
        std_curve = np.std(curves_map[name], axis=0)
        xs = np.arange(1, steps + 1)
        plt.plot(xs, mean_curve, color=col, linestyle=ls, linewidth=2.4, label=name)
        plt.fill_between(xs, mean_curve - std_curve, mean_curve + std_curve, color=col, alpha=0.12)
    plt.title(f"Lifelong MAPF Empirical Benchmark ({num_agents} Agents, {num_trials}-Trial Avg)", fontweight='bold')
    plt.xlabel("Simulation Steps")
    plt.ylabel("Cumulative Completed Tasks")
    plt.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_benchmark_revised.png"), dpi=300)
    plt.close()
    return df


def exp3_long_horizon_cache_saturation(num_agents=10, steps=5000):
    print("\n" + "=" * 70)
    print(f"[Exp 3] Long-Horizon Cache Hit Rate Evolution ({steps} Steps)")
    print("=" * 70)

    p = LHTAPPPlanner(num_agents=num_agents, cache_max_size=10000, seed=42)
    for _ in range(steps):
        p.step()

    s = p.get_summary()
    checkpoints = [500, 1000, 2000, 3000, 4000, 5000]
    for cp in checkpoints:
        if cp <= steps:
            print(f"  Step {cp:4d} | Cumul. Hit Rate = {p.history_hit_rate[cp-1]*100:5.2f}% "
                  f"| Cache Entries = {p.history_cache_size[cp-1]} "
                  f"| Throughput = {p.history_throughput[cp-1]}")

    print(f"  Final ({steps} steps): HitRate={s['hit_rate']*100:.2f}%, "
          f"CacheEntries={s['cache_size']}, Evictions={s['cache_evictions']}, "
          f"RAM={s['cache_memory_mb']:.3f} MB, V/E Coll={s['vertex_collisions']}/{s['edge_swap_collisions']}")

    df = pd.DataFrame({
        'step': np.arange(1, steps + 1),
        'hit_rate_pct': np.array(p.history_hit_rate) * 100.0,
        'cache_size': p.history_cache_size,
        'throughput': p.history_throughput
    })
    df.to_csv(os.path.join(OUT_DIR, "exp3_cache_5000_steps.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(df['step'], df['hit_rate_pct'], color='#27ae60', linewidth=2.2)
    ax1.set_title("Cache Hit Rate Evolution (5,000 Steps)", fontweight='bold')
    ax1.set_xlabel("Simulation Step")
    ax1.set_ylabel("Cumulative Cache Hit Rate (%)")
    ax1.grid(True, linestyle='--', alpha=0.4)

    ax2.plot(df['step'], df['cache_size'], color='#2980b9', linewidth=2.2)
    ax2.set_title("Cache Occupancy Growth (5,000 Steps)", fontweight='bold')
    ax2.set_xlabel("Simulation Step")
    ax2.set_ylabel("Unique Cached (Start, Goal) Pairs")
    ax2.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_cache_saturation_5000.png"), dpi=300)
    plt.close()
    return s


def exp4_true_obstacle_robustness(num_agents=10, steps=500, num_trials=10):
    print("\n" + "=" * 70)
    print(f"[Exp 4] True Obstacle Density Robustness (N={num_agents}, {num_trials} trials)")
    print("=" * 70)

    densities = [0.05, 0.10, 0.20]
    rows = []
    for d in densities:
        thrs, v_coll, e_coll = [], 0, 0
        for t in range(num_trials):
            p = LHTAPPPlanner(num_agents=num_agents, obstacle_density=d, seed=300 + t)
            for _ in range(steps):
                p.step()
            s = p.get_summary()
            thrs.append(s['throughput'])
            v_coll += s['vertex_collisions']
            e_coll += s['edge_swap_collisions']
        row = {
            'Obstacle_Density_%': int(d * 100),
            'Mean_Throughput': np.mean(thrs),
            'Std_Dev': np.std(thrs),
            'Vertex_Collisions': v_coll,
            'Edge_Collisions': e_coll
        }
        rows.append(row)
        print(f"  Density {int(d*100):2d}% | Throughput = {row['Mean_Throughput']:.1f} ± {row['Std_Dev']:.1f} "
              f"| V/E Coll = {v_coll}/{e_coll}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "exp4_obstacle_robustness.csv"), index=False)

    plt.figure(figsize=(7.5, 5))
    xs = np.arange(len(densities))
    bars = plt.bar(xs, df['Mean_Throughput'], yerr=df['Std_Dev'], capsize=5, width=0.5,
                   color=['#3498db', '#2ecc71', '#e74c3c'], edgecolor='black')
    max_y = (df['Mean_Throughput'] + df['Std_Dev']).max()
    plt.ylim(0, max_y * 1.2)
    plt.xticks(xs, [f"{int(d*100)}%" for d in densities])
    plt.xlabel("Obstacle Density (%)")
    plt.ylabel(f"Cumulative Throughput ({steps} steps, N={num_agents})")
    plt.title("Throughput Robustness Across True Obstacle Densities", fontweight='bold')
    for bar, m, sd in zip(bars, df['Mean_Throughput'], df['Std_Dev']):
        plt.text(bar.get_x() + bar.get_width() / 2, m + sd + max_y * 0.02,
                 f"{m:.1f} ± {sd:.1f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_robustness_revised.png"), dpi=300)
    plt.close()
    return df


def exp5_scalability_and_memory_eviction():
    print("\n" + "=" * 70)
    print("[Exp 5] Scalability (N=5..15, 500 steps) & Large-Scale Memory/Eviction (N=20,50,80, 2000 steps)")
    print("=" * 70)

    # Part A: Standard scalability (5 trials, 500 steps)
    small_rows = []
    for n in [5, 8, 10, 12, 15]:
        thrs, v_c, e_c = [], 0, 0
        for t in range(5):
            p = LHTAPPPlanner(num_agents=n, seed=400 + t)
            for _ in range(500):
                p.step()
            s = p.get_summary()
            thrs.append(s['throughput'])
            v_c += s['vertex_collisions']
            e_c += s['edge_swap_collisions']
        row = {
            'Agents': n, 'Mean': np.mean(thrs), 'Std': np.std(thrs),
            'Min': np.min(thrs), 'Max': np.max(thrs),
            'Vertex_Collisions': v_c, 'Edge_Collisions': e_c
        }
        small_rows.append(row)
        print(f"  [500 steps] N={n:2d} | Mean={row['Mean']:.1f} ± {row['Std']:.2f} "
              f"(Min={row['Min']}/Max={row['Max']}) | V/E Coll={v_c}/{e_c}")

    pd.DataFrame(small_rows).to_csv(os.path.join(OUT_DIR, "exp5a_scalability_5_15.csv"), index=False)

    # Part B: Large-scale 2000-step stability + cache memory & eviction test (R2 #5)
    large_rows = []
    curves = {}
    for n in [20, 50, 80]:
        p = LHTAPPPlanner(num_agents=n, cache_max_size=10000, seed=500)
        for _ in range(2000):
            p.step()
        s = p.get_summary()
        curves[n] = p.history_throughput
        row = {
            'Agents': n,
            'Cache_Cap': '10000 (LRU)',
            'Throughput': s['throughput'],
            'HitRate_%': s['hit_rate'] * 100,
            'Cache_Entries': s['cache_size'],
            'Evictions': s['cache_evictions'],
            'Cache_RAM_MB': s['cache_memory_mb'],
            'Mean_Latency_ms': s['mean_latency_ms'],
            'Vertex_Collisions': s['vertex_collisions'],
            'Edge_Collisions': s['edge_swap_collisions'],
        }
        large_rows.append(row)
        print(f"  [2000 steps] N={n:2d} (cap=10k) | Thr={s['throughput']} | Hit={s['hit_rate']*100:.1f}% "
              f"| Entries={s['cache_size']} | Evict={s['cache_evictions']} "
              f"| RAM={s['cache_memory_mb']:.2f} MB | V/E Coll={s['vertex_collisions']}/{s['edge_swap_collisions']}")

    # Explicit eviction sensitivity test at N=80 (cap=2,000 vs cap=10,000) for R2 #5
    p_tight = LHTAPPPlanner(num_agents=80, cache_max_size=2000, seed=500)
    for _ in range(2000):
        p_tight.step()
    st = p_tight.get_summary()
    large_rows.append({
        'Agents': 80,
        'Cache_Cap': '2000 (LRU Tight)',
        'Throughput': st['throughput'],
        'HitRate_%': st['hit_rate'] * 100,
        'Cache_Entries': st['cache_size'],
        'Evictions': st['cache_evictions'],
        'Cache_RAM_MB': st['cache_memory_mb'],
        'Mean_Latency_ms': st['mean_latency_ms'],
        'Vertex_Collisions': st['vertex_collisions'],
        'Edge_Collisions': st['edge_swap_collisions'],
    })
    print(f"  [2000 steps] N=80 (cap=2k ) | Thr={st['throughput']} | Hit={st['hit_rate']*100:.1f}% "
          f"| Entries={st['cache_size']} | Evict={st['cache_evictions']} "
          f"| RAM={st['cache_memory_mb']:.2f} MB | V/E Coll={st['vertex_collisions']}/{st['edge_swap_collisions']}")

    pd.DataFrame(large_rows).to_csv(os.path.join(OUT_DIR, "exp5b_large_scale_memory.csv"), index=False)

    plt.figure(figsize=(10, 5.5))
    for n, col in [(20, '#3498db'), (50, '#e67e22'), (80, '#2ecc71')]:
        plt.plot(range(1, 2001), curves[n], linewidth=2.2, color=col, label=f"{n} Agents")
    plt.title("Long-Term Operational Stability (2,000 Steps)", fontweight='bold')
    plt.xlabel("Simulation Steps")
    plt.ylabel("Cumulative Throughput")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_long_term_revised.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    exp1_ablation_fairness_collisions()
    exp2_real_baselines_benchmark()
    exp3_long_horizon_cache_saturation()
    exp4_true_obstacle_robustness()
    exp5_scalability_and_memory_eviction()
    print(f"\nAll revision experiments finished. Outputs saved in ./{OUT_DIR}/")