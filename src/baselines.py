"""
Baseline Scheduling Algorithms
Used to compare against ABC in experiments.

Algorithms:
  - Round Robin (RR)
  - First Come First Served (FCFS) → min-load greedy
  - Min-Min (classic cloud scheduling heuristic)
  - Particle Swarm Optimization (PSO)
  - Genetic Algorithm (GA)
"""

import random
import numpy as np
import copy


# ------------------------------------------------------------------ #
#  Simple Heuristics                                                   #
# ------------------------------------------------------------------ #

def round_robin(tasks, vms, evaluator):
    assignment = [i % len(vms) for i in range(len(tasks))]
    fitness, metrics = evaluator.evaluate(assignment)
    return assignment, fitness, metrics


def min_min(tasks, vms, evaluator):
    """
    Min-Min: iteratively assign the task with minimum completion time
    on its best-fit VM.
    """
    n_tasks = len(tasks)
    n_vms   = len(vms)
    vm_ready = [0.0] * n_vms
    assignment = [-1] * n_tasks
    scheduled  = [False] * n_tasks

    for _ in range(n_tasks):
        best_task, best_vm, best_ct = -1, -1, float('inf')
        for t_idx in range(n_tasks):
            if scheduled[t_idx]:
                continue
            for v_idx in range(n_vms):
                ct = vm_ready[v_idx] + vms[v_idx].compute_time(tasks[t_idx])
                if ct < best_ct:
                    best_ct, best_task, best_vm = ct, t_idx, v_idx
        assignment[best_task] = best_vm
        vm_ready[best_vm] += vms[best_vm].compute_time(tasks[best_task])
        scheduled[best_task] = True

    fitness, metrics = evaluator.evaluate(assignment)
    return assignment, fitness, metrics


# ------------------------------------------------------------------ #
#  Particle Swarm Optimization (PSO)                                   #
# ------------------------------------------------------------------ #

class PSOScheduler:
    def __init__(self, evaluator, n_particles=30, max_iter=100,
                 w=0.7, c1=1.5, c2=1.5, seed=42):
        self.evaluator   = evaluator
        self.n_tasks     = evaluator.n_tasks
        self.n_vms       = evaluator.n_vms
        self.n_particles = n_particles
        self.max_iter    = max_iter
        self.w, self.c1, self.c2 = w, c1, c2
        self.history     = []
        random.seed(seed); np.random.seed(seed)

    def _rand_pos(self):
        return np.array([random.randint(0, self.n_vms - 1)
                         for _ in range(self.n_tasks)], dtype=float)

    def run(self, verbose=True):
        positions  = [self._rand_pos() for _ in range(self.n_particles)]
        velocities = [np.zeros(self.n_tasks) for _ in range(self.n_particles)]
        pbest_pos  = [p.copy() for p in positions]
        pbest_fit  = [self.evaluator.evaluate(p.astype(int).tolist())[0]
                      for p in positions]
        gbest_idx  = int(np.argmin(pbest_fit))
        gbest_pos  = pbest_pos[gbest_idx].copy()
        gbest_fit  = pbest_fit[gbest_idx]
        self.history = [gbest_fit]

        if verbose:
            print(f"\n  PSO | particles={self.n_particles} iter={self.max_iter}")

        for it in range(self.max_iter):
            for i in range(self.n_particles):
                r1, r2 = np.random.rand(self.n_tasks), np.random.rand(self.n_tasks)
                velocities[i] = (self.w * velocities[i]
                                 + self.c1 * r1 * (pbest_pos[i] - positions[i])
                                 + self.c2 * r2 * (gbest_pos    - positions[i]))
                positions[i] = np.clip(positions[i] + velocities[i], 0, self.n_vms - 1)
                asgn = (np.round(positions[i]) % self.n_vms).astype(int).tolist()
                fit, _ = self.evaluator.evaluate(asgn)
                if fit < pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = positions[i].copy()
                if fit < gbest_fit:
                    gbest_fit = fit
                    gbest_pos = positions[i].copy()
            self.history.append(gbest_fit)
            if verbose and it % 10 == 0:
                print(f"    Iter {it:>4d} | best_fit={gbest_fit:.5f}")

        best_asgn = (np.round(gbest_pos) % self.n_vms).astype(int).tolist()
        best_fit, best_met = self.evaluator.evaluate(best_asgn)
        return best_asgn, best_fit, best_met


# ------------------------------------------------------------------ #
#  Genetic Algorithm (GA)                                              #
# ------------------------------------------------------------------ #

class GAScheduler:
    def __init__(self, evaluator, pop_size=30, max_gen=100,
                 crossover_rate=0.8, mutation_rate=0.1, seed=42):
        self.evaluator      = evaluator
        self.n_tasks        = evaluator.n_tasks
        self.n_vms          = evaluator.n_vms
        self.pop_size       = pop_size
        self.max_gen        = max_gen
        self.crossover_rate = crossover_rate
        self.mutation_rate  = mutation_rate
        self.history        = []
        random.seed(seed); np.random.seed(seed)

    def _rand_chrom(self):
        return [random.randint(0, self.n_vms - 1) for _ in range(self.n_tasks)]

    def _tournament(self, pop, fits, k=3):
        idx = random.sample(range(len(pop)), k)
        best = min(idx, key=lambda i: fits[i])
        return pop[best][:]

    def _crossover(self, p1, p2):
        if random.random() < self.crossover_rate:
            pt = random.randint(1, self.n_tasks - 2)
            return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]
        return p1[:], p2[:]

    def _mutate(self, chrom):
        return [random.randint(0, self.n_vms - 1) if random.random() < self.mutation_rate
                else g for g in chrom]

    def run(self, verbose=True):
        pop  = [self._rand_chrom() for _ in range(self.pop_size)]
        fits = [self.evaluator.evaluate(c)[0] for c in pop]
        best_idx = int(np.argmin(fits))
        best_fit = fits[best_idx]
        best_chrom = pop[best_idx][:]
        self.history = [best_fit]

        if verbose:
            print(f"\n  GA  | pop={self.pop_size} gen={self.max_gen}")

        for gen in range(self.max_gen):
            new_pop = [best_chrom[:]]   # elitism: keep best
            while len(new_pop) < self.pop_size:
                p1 = self._tournament(pop, fits)
                p2 = self._tournament(pop, fits)
                c1, c2 = self._crossover(p1, p2)
                new_pop.extend([self._mutate(c1), self._mutate(c2)])
            pop  = new_pop[:self.pop_size]
            fits = [self.evaluator.evaluate(c)[0] for c in pop]
            best_idx = int(np.argmin(fits))
            if fits[best_idx] < best_fit:
                best_fit   = fits[best_idx]
                best_chrom = pop[best_idx][:]
            self.history.append(best_fit)
            if verbose and gen % 10 == 0:
                print(f"    Gen  {gen:>4d} | best_fit={best_fit:.5f}")

        best_fit_f, best_met = self.evaluator.evaluate(best_chrom)
        return best_chrom, best_fit_f, best_met
