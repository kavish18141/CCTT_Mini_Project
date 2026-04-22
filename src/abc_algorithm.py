"""
Artificial Bee Colony (ABC) Algorithm
Adapted for Cloud Task Scheduling

Phases:
  1. Employed Bees  — exploit known food sources (solutions)
  2. Onlooker Bees  — select food sources by roulette-wheel; exploit further
  3. Scout Bees     — abandon exhausted sources; explore randomly

Enhancements over standard ABC:
  - Opposition-Based Initialization (OBI) for diverse starting population
  - Lévy Flight perturbation in scout phase for better exploration
  - Greedy selection with tournament to balance exploitation/exploration
"""

import numpy as np
import random
import math
import copy


class FoodSource:
    """Represents one bee's solution (food source = task-to-VM assignment)."""
    def __init__(self, assignment, fitness, metrics):
        self.assignment = assignment[:]   # list of vm_id per task
        self.fitness    = fitness
        self.metrics    = metrics
        self.trial      = 0              # abandonment counter

    def copy(self):
        fs = FoodSource(self.assignment[:], self.fitness, dict(self.metrics))
        fs.trial = self.trial
        return fs


class ABCScheduler:
    """
    Artificial Bee Colony algorithm for cloud task scheduling.

    Parameters
    ----------
    evaluator   : FitnessEvaluator
    colony_size : int   — number of employed bees (= number of food sources)
    max_cycles  : int   — maximum iteration count
    limit       : int   — abandonment threshold (trials before scout replaces)
    seed        : int   — random seed for reproducibility
    """

    def __init__(self, evaluator, colony_size=30, max_cycles=100, limit=None, seed=42):
        self.evaluator   = evaluator
        self.n_tasks     = evaluator.n_tasks
        self.n_vms       = evaluator.n_vms
        self.colony_size = colony_size
        self.max_cycles  = max_cycles
        self.limit       = limit if limit else max(10, self.n_tasks // 2)
        self.seed        = seed

        np.random.seed(seed)
        random.seed(seed)

        # State
        self.food_sources = []
        self.best_source  = None
        self.history      = []          # best fitness per cycle

    # ------------------------------------------------------------------ #
    #  Initialization                                                      #
    # ------------------------------------------------------------------ #

    def _random_assignment(self):
        return [random.randint(0, self.n_vms - 1) for _ in range(self.n_tasks)]

    def _opposite_assignment(self, assignment):
        """Opposition-based: flip each vm_id to (n_vms - 1 - vm_id)"""
        return [(self.n_vms - 1 - v) for v in assignment]

    def initialize(self):
        """Generate initial food sources using Opposition-Based Initialization."""
        candidates = []
        for _ in range(self.colony_size):
            asgn = self._random_assignment()
            fit, met = self.evaluator.evaluate(asgn)
            candidates.append(FoodSource(asgn, fit, met))

            # opposite candidate
            opp_asgn = self._opposite_assignment(asgn)
            opp_fit, opp_met = self.evaluator.evaluate(opp_asgn)
            candidates.append(FoodSource(opp_asgn, opp_fit, opp_met))

        # Keep best colony_size solutions
        candidates.sort(key=lambda fs: fs.fitness)
        self.food_sources = candidates[:self.colony_size]
        self._update_best()

    # ------------------------------------------------------------------ #
    #  Bee Phases                                                          #
    # ------------------------------------------------------------------ #

    def _neighbour_assignment(self, assignment, partner_assignment):
        """
        Employed/onlooker bee: perturb one random dimension using a
        partner food source (standard ABC perturbation).
        new_val = curr_val + phi * (curr_val - partner_val)
        clipped and rounded to valid vm range.
        """
        new_asgn = assignment[:]
        dim = random.randint(0, self.n_tasks - 1)
        phi = random.uniform(-1, 1)
        val = assignment[dim] + phi * (assignment[dim] - partner_assignment[dim])
        new_asgn[dim] = int(round(val)) % self.n_vms
        return new_asgn

    def _levy_flight(self, assignment):
        """
        Scout enhancement: Lévy flight step.
        Multiple dimensions are changed proportional to a heavy-tail draw.
        """
        new_asgn = assignment[:]
        beta = 1.5
        sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
                 (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
        u = np.random.normal(0, sigma, self.n_tasks)
        v = np.random.normal(0, 1,     self.n_tasks)
        step = u / (np.abs(v) ** (1 / beta))
        n_dims = max(1, int(0.1 * self.n_tasks))  # change ~10% of dimensions
        dims = np.argsort(np.abs(step))[-n_dims:]
        for d in dims:
            new_val = assignment[d] + int(round(step[d]))
            new_asgn[d] = new_val % self.n_vms
        return new_asgn

    def employed_bee_phase(self):
        for i, fs in enumerate(self.food_sources):
            partner = random.choice([s for j, s in enumerate(self.food_sources) if j != i])
            new_asgn = self._neighbour_assignment(fs.assignment, partner.assignment)
            new_fit, new_met = self.evaluator.evaluate(new_asgn)
            if new_fit < fs.fitness:
                self.food_sources[i] = FoodSource(new_asgn, new_fit, new_met)
            else:
                self.food_sources[i].trial += 1

    def onlooker_bee_phase(self):
        """Roulette-wheel selection: better sources attract more onlookers."""
        # Convert fitness to probability (lower fitness = higher prob)
        fitnesses = np.array([fs.fitness for fs in self.food_sources])
        inv_fit   = 1.0 / (fitnesses + 1e-9)
        probs     = inv_fit / inv_fit.sum()

        for _ in range(self.colony_size):
            i = np.random.choice(len(self.food_sources), p=probs)
            fs = self.food_sources[i]
            partner = self.food_sources[np.random.choice(len(self.food_sources))]
            new_asgn = self._neighbour_assignment(fs.assignment, partner.assignment)
            new_fit, new_met = self.evaluator.evaluate(new_asgn)
            if new_fit < fs.fitness:
                self.food_sources[i] = FoodSource(new_asgn, new_fit, new_met)
            else:
                self.food_sources[i].trial += 1

    def scout_bee_phase(self):
        """Replace exhausted food sources with Lévy-flight-based scouts."""
        for i, fs in enumerate(self.food_sources):
            if fs.trial >= self.limit:
                # Start from best known, apply Lévy flight
                new_asgn = self._levy_flight(self.best_source.assignment)
                new_fit, new_met = self.evaluator.evaluate(new_asgn)
                self.food_sources[i] = FoodSource(new_asgn, new_fit, new_met)

    # ------------------------------------------------------------------ #
    #  Main Loop                                                           #
    # ------------------------------------------------------------------ #

    def _update_best(self):
        cycle_best = min(self.food_sources, key=lambda fs: fs.fitness)
        if self.best_source is None or cycle_best.fitness < self.best_source.fitness:
            self.best_source = cycle_best.copy()

    def run(self, verbose=True):
        """Execute ABC and return best solution found."""
        if verbose:
            print(f"\n{'='*60}")
            print(f"  ABC Scheduler  |  tasks={self.n_tasks}  vms={self.n_vms}")
            print(f"  colony={self.colony_size}  max_cycles={self.max_cycles}  limit={self.limit}")
            print(f"{'='*60}")

        self.initialize()
        self.history = [self.best_source.fitness]

        for cycle in range(1, self.max_cycles + 1):
            self.employed_bee_phase()
            self.onlooker_bee_phase()
            self.scout_bee_phase()
            self._update_best()
            self.history.append(self.best_source.fitness)

            if verbose and (cycle % 10 == 0 or cycle == 1):
                m = self.best_source.metrics
                print(f"  Cycle {cycle:>4d} | fitness={m['fitness']:.5f} | "
                      f"makespan={m['makespan']:.2f}s | "
                      f"energy={m['energy']:.1f}W | "
                      f"SLA_viol={m['sla_violation']:.1f}%")

        if verbose:
            print(f"\n  ✓ Finished. Best fitness = {self.best_source.fitness:.6f}")
            print(f"{'='*60}\n")

        return self.best_source
