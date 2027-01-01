import heapq
import importlib
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = BASE_DIR / "lib"
VIS_DIR = BASE_DIR / "visualisasi"
OUT_DIR = BASE_DIR / "outputs"
VIS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

ga = importlib.import_module("LIBRARY - (Genetic Algorithm) Math Library")

NODES = ["A", "B", "C", "D", "E"]
LIMIT_FITNESS = 9999.0


@dataclass
class GAConfig:
    pop_size: int = 50
    generations: int = 60
    mutation_rate: float = 0.2
    crossover_rate: float = 0.85
    elitism: bool = True
    selection: str = "tournament"
    use_repair: bool = True
    seed: int = 42


class NetworkTopology:
    def __init__(self, nodes: List[str], adj: Dict[str, List[Tuple[str, float]]]):
        self.nodes = nodes
        self.adj = adj
        self.matrix_dict = {n: {nb: w for nb, w in adj[n]} for n in nodes}

    @classmethod
    def base_topology(cls) -> "NetworkTopology":
        edges = [("A", "E", 1.0), ("A", "B", 6.0), ("B", "C", 2.0), ("B", "D", 2.0), ("C", "D", 1.0), ("E", "D", 1.0)]
        adj: Dict[str, List[Tuple[str, float]]] = {n: [] for n in NODES}
        for u, v, w in edges:
            adj[u].append((v, w))
            adj[v].append((u, w))
        return cls(NODES, adj)


class ModularPathGA:
    def __init__(self, cfg: GAConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)

    def _sample_path(self, graph: NetworkTopology, src: str, dst: str) -> List[str]:
        path, visited, cur = [src], {src}, src
        for _ in range(len(graph.nodes) * 2):
            if cur == dst:
                return path
            opts = [nb for nb, _ in graph.adj.get(cur, [])]
            if not opts:
                break
            if self.cfg.use_repair:
                unv = [nb for nb in opts if nb not in visited]
                if not unv:
                    if len(path) > 1:
                        path.pop()
                        cur = path[-1]
                        continue
                    break
                nxt = self.rng.choice(unv)
            else:
                nxt = self.rng.choice(opts)
            path.append(nxt)
            visited.add(nxt)
            cur = nxt
        return path

    def _crossover(self, graph: NetworkTopology, p1: List[str], p2: List[str]) -> List[str]:
        shared = [n for n in p1[1:-1] if n in p2[1:-1]]
        if not shared:
            return p1[:]
        piv = self.rng.choice(shared)
        child = p1[: p1.index(piv)] + p2[p2.index(piv) :]
        if not self.cfg.use_repair:
            return child
        dedup = list(dict.fromkeys(child))
        return dedup if dedup[-1] == p1[-1] else self._sample_path(graph, p1[0], p1[-1])

    def _mutate(self, graph: NetworkTopology, chrom: List[str], dst: str) -> List[str]:
        if self.rng.random() > self.cfg.mutation_rate or len(chrom) < 3:
            return chrom
        cut = self.rng.randint(1, len(chrom) - 2)
        return chrom[:cut] + self._sample_path(graph, chrom[cut], dst)

    def _select(self, pop: List[List[str]], costs: List[float]) -> List[str]:
        if self.cfg.selection == "roulette":
            inv = [1.0 / (1.0 + max(c, 0.0)) for c in costs]
            r, acc = self.rng.uniform(0, sum(inv)), 0.0
            for ch, w in zip(pop, inv):
                acc += w
                if acc >= r:
                    return ch
            return pop[-1]
        idxs = self.rng.sample(range(len(pop)), min(3, len(pop)))
        return pop[min(idxs, key=lambda i: costs[i])]

    def solve(self, graph: NetworkTopology, src: str, dst: str):
        pop = [self._sample_path(graph, src, dst) for _ in range(self.cfg.pop_size)]
        cost_fn = lambda c: ga.calculate_path_weight(c, graph.matrix_dict, LIMIT_FITNESS) or 1e6
        costs = [cost_fn(c) for c in pop]
        best_cost = min(costs)
        history = [best_cost]

        for _ in range(self.cfg.generations):
            ranked = sorted(zip(pop, costs), key=lambda x: x[1])
            next_pop = [ranked[0][0][:]] if self.cfg.elitism else []
            while len(next_pop) < self.cfg.pop_size:
                p1, p2 = self._select(pop, costs), self._select(pop, costs)
                ch = self._crossover(graph, p1, p2) if self.rng.random() < self.cfg.crossover_rate else p1[:]
                next_pop.append(self._mutate(graph, ch, dst))
            pop = next_pop
            costs = [cost_fn(c) for c in pop]
            best_cost = min(best_cost, min(costs))
            history.append(best_cost)
        return best_cost, history


def dijkstra_cost(graph: NetworkTopology, src: str, dst: str) -> float:
    dist = {n: math.inf for n in graph.nodes}
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == dst:
            return d
        for v, w in graph.adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (dist[v], v))
    return dist[dst]


def simulated_annealing_route(graph: NetworkTopology, src: str, dst: str, seed: int = 42, iters: int = 200):
    rng = random.Random(seed)
    sampler = ModularPathGA(GAConfig(seed=seed))
    cur = sampler._sample_path(graph, src, dst)
    cur_c = ga.calculate_path_weight(cur, graph.matrix_dict, LIMIT_FITNESS) or 1e6
    best_c, temp, hist = cur_c, 20.0, [cur_c]
    for _ in range(iters):
        cand = sampler._sample_path(graph, src, dst)
        cand_c = ga.calculate_path_weight(cand, graph.matrix_dict, LIMIT_FITNESS) or 1e6
        if cand_c - cur_c <= 0 or rng.random() < math.exp(-(cand_c - cur_c) / max(temp, 1e-6)):
            cur, cur_c = cand, cand_c
            best_c = min(best_c, cur_c)
        temp *= 0.97
        hist.append(best_c)
    return best_c, hist


def main() -> None:
    print("EKSPERIMEN MODULAR OPTIMASI JARINGAN (GENETIC ALGORITHM)")
    graph = NetworkTopology.base_topology()
    opt_cost = dijkstra_cost(graph, "A", "C")
    seeds = [11, 22, 33, 44, 55]

    hp_rows, sample_histories = [], {}
    for pop_s in [20, 50, 100]:
        for mut in [0.05, 0.2, 0.4]:
            costs = []
            for s in seeds:
                c, hist = ModularPathGA(GAConfig(pop_size=pop_s, mutation_rate=mut, seed=s)).solve(graph, "A", "C")
                costs.append(c)
                if s == seeds[0]:
                    sample_histories[f"pop={pop_s},mut={mut}"] = hist
            mean_c = float(np.mean(costs))
            hp_rows.append({"label": f"P{pop_s}/M{mut}", "gap_pct": round(((mean_c - opt_cost) / opt_cost) * 100.0, 2)})

    _, sa_hist = simulated_annealing_route(graph, "A", "C", seed=seeds[0])
    sample_histories["SimulatedAnnealing"] = sa_hist

    fig1, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.barh([r["label"] for r in hp_rows], [r["gap_pct"] for r in hp_rows], color="#3498db")
    ax1.set_title("Optimality Gap (%) per Konfigurasi Hyperparameter GA", fontweight="bold")
    ax1.set_xlabel("Gap vs Dijkstra (%)")
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    fig1.tight_layout()
    fig1.savefig(VIS_DIR / "VISUALISASI - (Genetic Algorithm) Ringkasan Optimality Gap Hyperparameter.png", dpi=150)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(9, 4.8))
    for k in ["pop=20,mut=0.05", "pop=50,mut=0.2", "pop=100,mut=0.4", "SimulatedAnnealing"]:
        ax2.plot(sample_histories[k], linewidth=2, label=k)
    ax2.set_title("Kurva Konvergensi Biaya Rute per Generasi/Iterasi", fontweight="bold")
    ax2.set_xlabel("Generasi / Iterasi")
    ax2.set_ylabel("Best Cost (ms)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(VIS_DIR / "VISUALISASI - (Genetic Algorithm) Kurva Konvergensi Eksperimen.png", dpi=150)
    plt.close(fig2)

    csv_path = OUT_DIR / "DATA - (Genetic Algorithm) Riwayat Konvergensi Eksperimen.csv"
    keys = list(sample_histories.keys())
    max_len = max(len(v) for v in sample_histories.values())
    with csv_path.open("w", encoding="utf-8") as f:
        f.write(",".join(["step"] + keys) + "\n")
        for i in range(max_len):
            f.write(",".join([str(i)] + [str(sample_histories[k][i]) if i < len(sample_histories[k]) else "" for k in keys]) + "\n")
    print(f"Laporan CSV tersimpan di: {csv_path}")
    print(f"Visualisasi tersimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
