"""
Fitness Function & Solution Evaluator
Computes makespan, energy consumption, SLA violation rate, and throughput.
Multi-objective fitness combines all metrics into a weighted score.
"""

import numpy as np


# Weights for multi-objective fitness (must sum to 1.0)
W_MAKESPAN  = 0.40
W_ENERGY    = 0.30
W_SLA       = 0.20
W_LB        = 0.10   # Load balancing


class FitnessEvaluator:
    """
    Evaluates a task-to-VM assignment (food source in ABC terms).
    A food source is a list: assignment[i] = vm_id for task i
    """

    def __init__(self, tasks, vms, deadline=None):
        self.tasks = tasks
        self.vms = vms
        self.n_tasks = len(tasks)
        self.n_vms = len(vms)
        # SLA deadline: if None, use 2x best-case schedule
        if deadline is None:
            total_work = sum(t.length for t in tasks)
            best_mips = max(v.mips for v in vms)
            self.deadline = (total_work / (best_mips * len(vms))) * 2.0
        else:
            self.deadline = deadline

    def evaluate(self, assignment):
        """
        Main fitness function. Lower is better.
        Returns (fitness, metrics_dict)
        """
        vm_finish_times = [0.0] * self.n_vms
        vm_total_load   = [0.0] * self.n_vms
        total_energy    = 0.0
        sla_violations  = 0

        task_finish_times = []

        for task_idx, vm_id in enumerate(assignment):
            task = self.tasks[task_idx]
            vm   = self.vms[vm_id]

            exec_time = vm.compute_time(task)
            start     = vm_finish_times[vm_id]
            finish    = start + exec_time

            vm_finish_times[vm_id] = finish
            vm_total_load[vm_id]  += exec_time
            task_finish_times.append(finish)

            # Energy: power × time
            total_energy += vm.energy_per_mips * task.length

            # SLA: task must finish before deadline
            if finish > self.deadline:
                sla_violations += 1

        makespan    = max(vm_finish_times)
        sla_rate    = sla_violations / self.n_tasks  # lower = better
        throughput  = self.n_tasks / makespan        # higher = better (invert for minimization)

        # Load balancing: std dev of VM loads (lower = more balanced)
        load_std = float(np.std(vm_total_load))

        # Normalize each objective to [0,1] range approximately
        norm_makespan = makespan / (self.deadline * 2 + 1e-9)
        norm_energy   = total_energy / (self.n_tasks * 50000 * 0.30 + 1e-9)
        norm_lb       = load_std / (makespan + 1e-9)

        fitness = (W_MAKESPAN * norm_makespan +
                   W_ENERGY   * norm_energy   +
                   W_SLA      * sla_rate       +
                   W_LB       * norm_lb)

        metrics = {
            "makespan":       round(makespan, 4),
            "energy":         round(total_energy, 4),
            "sla_violation":  round(sla_rate * 100, 2),   # percentage
            "throughput":     round(throughput, 4),
            "load_std":       round(load_std, 4),
            "fitness":        round(fitness, 6),
        }
        return fitness, metrics

    def decode_schedule(self, assignment):
        """Return detailed per-task schedule from an assignment vector."""
        vm_finish_times = [0.0] * self.n_vms
        schedule = []
        for task_idx, vm_id in enumerate(assignment):
            task = self.tasks[task_idx]
            vm   = self.vms[vm_id]
            exec_time = vm.compute_time(task)
            start  = vm_finish_times[vm_id]
            finish = start + exec_time
            vm_finish_times[vm_id] = finish
            schedule.append({
                "task_id":   task.task_id,
                "vm_id":     vm_id,
                "start":     round(start, 4),
                "finish":    round(finish, 4),
                "exec_time": round(exec_time, 4),
                "length":    task.length,
                "vm_mips":   vm.mips,
            })
        return schedule
