"""
Experiment Runner
Runs ABC vs all baselines across multiple scenarios.
Saves raw results to JSON and produces summary statistics.
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation.cloud_environment import Datacenter
from src.fitness       import FitnessEvaluator
from src.abc_algorithm import ABCScheduler
from src.baselines     import round_robin, min_min, PSOScheduler, GAScheduler


SCENARIOS = [
    {"n_tasks": 50,  "n_vms": 5,  "label": "Small   (50T / 5V)"},
    {"n_tasks": 100, "n_vms": 10, "label": "Medium  (100T / 10V)"},
    {"n_tasks": 200, "n_vms": 15, "label": "Large   (200T / 15V)"},
    {"n_tasks": 300, "n_vms": 20, "label": "X-Large (300T / 20V)"},
]

COLONY_SIZE = 30
MAX_CYCLES  = 100
N_RUNS      = 5   # independent runs per algorithm per scenario


def run_experiments(n_runs=N_RUNS, verbose=False):
    all_results = {}

    for sc in SCENARIOS:
        label    = sc["label"]
        n_tasks  = sc["n_tasks"]
        n_vms    = sc["n_vms"]
        print(f"\n{'#'*65}")
        print(f"  SCENARIO: {label}")
        print(f"{'#'*65}")

        tasks = Datacenter.generate_tasks(n_tasks)
        vms   = Datacenter.generate_vms(n_vms)
        ev    = FitnessEvaluator(tasks, vms)

        sc_results = {
            "ABC":    {"fitness":[], "makespan":[], "energy":[], "sla":[], "time":[]},
            "PSO":    {"fitness":[], "makespan":[], "energy":[], "sla":[], "time":[]},
            "GA":     {"fitness":[], "makespan":[], "energy":[], "sla":[], "time":[]},
            "RR":     {"fitness":[], "makespan":[], "energy":[], "sla":[], "time":[]},
            "MinMin": {"fitness":[], "makespan":[], "energy":[], "sla":[], "time":[]},
        }
        abc_history = None

        for run in range(n_runs):
            seed = run * 100 + n_tasks

            # --- ABC ---
            t0  = time.time()
            abc = ABCScheduler(ev, colony_size=COLONY_SIZE,
                               max_cycles=MAX_CYCLES, seed=seed)
            best = abc.run(verbose=verbose)
            elapsed = time.time() - t0
            m = best.metrics
            sc_results["ABC"]["fitness"].append(m["fitness"])
            sc_results["ABC"]["makespan"].append(m["makespan"])
            sc_results["ABC"]["energy"].append(m["energy"])
            sc_results["ABC"]["sla"].append(m["sla_violation"])
            sc_results["ABC"]["time"].append(round(elapsed, 3))
            if abc_history is None:
                abc_history = abc.history

            # --- PSO ---
            t0  = time.time()
            pso = PSOScheduler(ev, n_particles=COLONY_SIZE,
                               max_iter=MAX_CYCLES, seed=seed)
            _, pfit, pmet = pso.run(verbose=verbose)
            elapsed = time.time() - t0
            sc_results["PSO"]["fitness"].append(pmet["fitness"])
            sc_results["PSO"]["makespan"].append(pmet["makespan"])
            sc_results["PSO"]["energy"].append(pmet["energy"])
            sc_results["PSO"]["sla"].append(pmet["sla_violation"])
            sc_results["PSO"]["time"].append(round(elapsed, 3))

            # --- GA ---
            t0 = time.time()
            ga = GAScheduler(ev, pop_size=COLONY_SIZE,
                             max_gen=MAX_CYCLES, seed=seed)
            _, gfit, gmet = ga.run(verbose=verbose)
            elapsed = time.time() - t0
            sc_results["GA"]["fitness"].append(gmet["fitness"])
            sc_results["GA"]["makespan"].append(gmet["makespan"])
            sc_results["GA"]["energy"].append(gmet["energy"])
            sc_results["GA"]["sla"].append(gmet["sla_violation"])
            sc_results["GA"]["time"].append(round(elapsed, 3))

            # --- Round Robin ---
            t0 = time.time()
            _, _, rrmet = round_robin(tasks, vms, ev)
            elapsed = time.time() - t0
            sc_results["RR"]["fitness"].append(rrmet["fitness"])
            sc_results["RR"]["makespan"].append(rrmet["makespan"])
            sc_results["RR"]["energy"].append(rrmet["energy"])
            sc_results["RR"]["sla"].append(rrmet["sla_violation"])
            sc_results["RR"]["time"].append(round(elapsed, 4))

            # --- Min-Min ---
            t0 = time.time()
            _, _, mmmet = min_min(tasks, vms, ev)
            elapsed = time.time() - t0
            sc_results["MinMin"]["fitness"].append(mmmet["fitness"])
            sc_results["MinMin"]["makespan"].append(mmmet["makespan"])
            sc_results["MinMin"]["energy"].append(mmmet["energy"])
            sc_results["MinMin"]["sla"].append(mmmet["sla_violation"])
            sc_results["MinMin"]["time"].append(round(elapsed, 4))

            print(f"  Run {run+1}/{n_runs} done")

        # Print summary table
        print(f"\n  {'Algorithm':<10} {'Makespan':>10} {'Energy':>10} {'SLA%':>8} {'Fitness':>10}")
        print(f"  {'-'*50}")
        for alg, res in sc_results.items():
            import statistics
            mk = statistics.mean(res["makespan"])
            en = statistics.mean(res["energy"])
            sl = statistics.mean(res["sla"])
            fi = statistics.mean(res["fitness"])
            print(f"  {alg:<10} {mk:>10.2f} {en:>10.1f} {sl:>8.2f} {fi:>10.5f}")

        all_results[label] = {
            "scenario": sc,
            "results":  sc_results,
            "abc_convergence": abc_history,
        }

    # Save
    os.makedirs("results", exist_ok=True)
    with open("results/experiment_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\n  Results saved to results/experiment_results.json")
    return all_results


if __name__ == "__main__":
    run_experiments(n_runs=N_RUNS, verbose=False)
