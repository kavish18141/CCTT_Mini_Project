"""
Main Entry Point
Runs the full pipeline:
  1. Cloud simulation
  2. ABC scheduling
  3. All baselines
  4. Experiments
  5. Visualization
  6. Results summary
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulation.cloud_environment import Datacenter
from src.fitness       import FitnessEvaluator
from src.abc_algorithm import ABCScheduler
from src.baselines     import round_robin, min_min, PSOScheduler, GAScheduler
from src.experiments   import run_experiments
from src.visualizer    import generate_all_plots


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║   ABC Algorithm for Cloud Optimization                       ║
║   Artificial Bee Colony — Task Scheduling in Cloud           ║
╚══════════════════════════════════════════════════════════════╝
"""


def demo_single_run():
    """Quick demo: 50 tasks, 5 VMs, single ABC run."""
    print("\n" + "─"*60)
    print("  DEMO: Single ABC Run (50 tasks, 5 VMs)")
    print("─"*60)

    tasks = Datacenter.generate_tasks(50)
    vms   = Datacenter.generate_vms(5)
    ev    = FitnessEvaluator(tasks, vms)

    # ABC
    abc  = ABCScheduler(ev, colony_size=20, max_cycles=50, seed=0)
    best = abc.run(verbose=True)
    print("\n  Best Solution Metrics:")
    for k, v in best.metrics.items():
        print(f"    {k:<20} {v}")

    # Compare with baselines
    print("\n  Baseline Comparison:")
    _, _, rr_met  = round_robin(tasks, vms, ev)
    _, _, mm_met  = min_min(tasks, vms, ev)
    print(f"    {'Algorithm':<12} {'Makespan':>10} {'Energy':>10} {'SLA%':>8} {'Fitness':>10}")
    print(f"    {'─'*52}")
    for name, met in [("ABC", best.metrics), ("RoundRobin", rr_met), ("Min-Min", mm_met)]:
        print(f"    {name:<12} {met['makespan']:>10.2f} "
              f"{met['energy']:>10.1f} {met['sla_violation']:>8.2f} "
              f"{met['fitness']:>10.5f}")

    # Show best schedule (first 5 tasks)
    schedule = ev.decode_schedule(best.assignment)
    print("\n  Sample Schedule (first 5 tasks):")
    print(f"    {'Task':>5} {'VM':>4} {'Start':>8} {'Finish':>8} {'ExecTime':>10}")
    print(f"    {'─'*40}")
    for row in schedule[:5]:
        print(f"    {row['task_id']:>5} {row['vm_id']:>4} "
              f"{row['start']:>8.3f} {row['finish']:>8.3f} {row['exec_time']:>10.3f}")


def main():
    print(BANNER)

    print("Step 1: Running demo single ABC run...")
    demo_single_run()

    print("\n\nStep 2: Running full experiments (all scenarios, all algorithms)...")
    all_results = run_experiments(n_runs=3, verbose=False)

    print("\nStep 3: Generating all plots...")
    generate_all_plots()

    print("\n" + "="*60)
    print("  PROJECT COMPLETE")
    print("  Results  → results/experiment_results.json")
    print("  Figures  → results/figures/")
    print("="*60)


if __name__ == "__main__":
    main()
