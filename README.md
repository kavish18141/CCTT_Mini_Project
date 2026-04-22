# ABC Algorithm for Cloud Optimization
### Artificial Bee Colony for Cloud Task Scheduling

---

## Project Structure

```
abc_cloud_optimizer/
├── main.py                        ← Run everything from here
├── simulation/
│   └── cloud_environment.py      ← Task, VM, Datacenter models
├── src/
│   ├── fitness.py                 ← Multi-objective fitness function
│   ├── abc_algorithm.py           ← ABC with OBI + Lévy flight
│   ├── baselines.py               ← RR, Min-Min, PSO, GA
│   ├── experiments.py             ← Full experiment runner
│   └── visualizer.py              ← Matplotlib chart generation
├── dashboard/
│   └── index.html                 ← Interactive web dashboard
└── results/
    ├── experiment_results.json    ← Raw experiment data
    └── figures/                   ← Generated charts (PNG)
```

---

## Quick Start

```bash
pip install numpy matplotlib
python main.py
```

---

## Algorithm: Enhanced ABC

Standard ABC (Karaboga, 2005) adapted for cloud scheduling with two enhancements:

| Enhancement | Description | Benefit |
|---|---|---|
| Opposition-Based Init | Generate and keep best of random + opposite | Richer starting diversity |
| Lévy Flight Scout | Heavy-tail random walk in scout phase | Escapes local optima |

### Fitness Function (Multi-objective)
```
F = 0.40 × makespan_norm + 0.30 × energy_norm + 0.20 × sla_rate + 0.10 × load_std_norm
```

### Three Bee Phases
1. **Employed Bees**: Exploit known solutions via neighbour perturbation
2. **Onlooker Bees**: Roulette-wheel selection → exploit better sources more
3. **Scout Bees**: Abandon exhausted sources → Lévy-flight exploration

---

## Experiments

| Scenario | Tasks | VMs | Algorithms Compared |
|---|---|---|---|
| Small | 50 | 5 | ABC, PSO, GA, Min-Min, Round Robin |
| Medium | 100 | 10 | ABC, PSO, GA, Min-Min, Round Robin |
| Large | 200 | 15 | ABC, PSO, GA, Min-Min, Round Robin |
| X-Large | 300 | 20 | ABC, PSO, GA, Min-Min, Round Robin |

---

## Key Results (Medium scenario, 100T/10V)

| Algorithm | Makespan (s) | Energy (W) | SLA Viol% | Fitness |
|---|---|---|---|---|
| **ABC** | **180.4** | 478,118 | **21.0** | 0.4562 |
| GA | 181.1 | 477,800 | 27.3 | 0.4724 |
| Min-Min | 158.3 | 515,067 | 28.0 | 0.4389 |
| PSO | 228.4 | 458,149 | 21.3 | 0.5415 |
| Round Robin | 506.9 | 339,772 | 47.0 | 1.0580 |

---

## Research Paper Target Sections

1. **Abstract** — ABC adaptation, multi-objective fitness, results summary
2. **Introduction** — Cloud scheduling challenges, metaheuristics motivation
3. **Related Work** — ABC variants + cloud scheduling literature
4. **System Model** — Task/VM/datacenter formulation
5. **Proposed Method** — Enhanced ABC with OBI + Lévy flight + fitness function
6. **Experiments** — 4 scenarios, 5 algorithms, 3 metrics
7. **Results** — Tables + figures from results/figures/
8. **Conclusion** — Contributions, limitations, future work

---

## Dependencies
- Python 3.8+
- numpy
- matplotlib
