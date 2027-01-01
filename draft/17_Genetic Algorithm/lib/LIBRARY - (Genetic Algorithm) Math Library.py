import random
from typing import Dict, List, Optional, Tuple


def calculate_path_weight(path: List[str], matrix_dict: Dict[str, Dict[str, float]], limit: float = 9999.0) -> Optional[float]:
    if len(path) < 2:
        return None
    total = 0.0
    for u, v in zip(path[:-1], path[1:]):
        if u not in matrix_dict or v not in matrix_dict[u]:
            return None
        w = matrix_dict[u][v]
        if w >= limit:
            return None
        total += w
    return total


def calculate_fitness(path: List[str], matrix_dict: Dict[str, Dict[str, float]], limit: float = 9999.0) -> float:
    weight = calculate_path_weight(path, matrix_dict, limit)
    return max(0.0, limit - weight) if weight is not None else 0.0


def fitness_to_time_ms(fitness: float, limit: float = 9999.0) -> Optional[float]:
    return (limit - fitness) if fitness > 0 else None


def calculate_roulette_probabilities(fitness_list: List[float]) -> Tuple[float, List[float], List[Tuple[float, float]]]:
    total_fitness = sum(fitness_list)
    if total_fitness == 0:
        return 0.0, [0.0] * len(fitness_list), [(0.0, 0.0)] * len(fitness_list)
    probs = [(f / total_fitness) * 100.0 for f in fitness_list]
    intervals, cum = [], 0.0
    for p in probs:
        intervals.append((cum, cum + p))
        cum += p
    return total_fitness, probs, intervals


def calculate_ftp_metrics(ping_time_ms: float, file_size_mb: float = 164.0) -> Tuple[float, float]:
    ping = max(ping_time_ms, 1.0)
    max_throughput_kbps = (64000.0 * 8.0) / (ping * 10.0)
    transfer_time_s = (file_size_mb * 1024.0) / max_throughput_kbps
    return round(max_throughput_kbps, 2), round(transfer_time_s, 2)


def random_valid_path(
    matrix_dict: Dict[str, Dict[str, float]],
    start: str,
    end: str,
    rng: random.Random,
    limit: float = 9999.0,
    max_attempts: int = 50,
) -> List[str]:
    for _ in range(max_attempts):
        path, visited, cur = [start], {start}, start
        while cur != end:
            cands = [n for n, w in matrix_dict.get(cur, {}).items() if w < limit and n not in visited]
            if not cands:
                break
            nxt = rng.choice(cands)
            path.append(nxt)
            visited.add(nxt)
            cur = nxt
        if cur == end:
            return path
    return [start, end]


def crossover_paths(p1: List[str], p2: List[str], end: str, rng: random.Random) -> Tuple[List[str], List[str]]:
    if p1[-1] != end or p2[-1] != end:
        return p1[:], p2[:]
    common = [n for n in p1[1:-1] if n in p2[1:-1]]
    if not common:
        return p1[:], p2[:]
    pivot = rng.choice(common)
    i1, i2 = p1.index(pivot), p2.index(pivot)
    c1, c2 = p1[:i1] + p2[i2:], p2[:i2] + p1[i1:]
    return (c1 if len(c1) == len(set(c1)) else p1[:]), (c2 if len(c2) == len(set(c2)) else p2[:])


def mutate_path(
    path: List[str],
    matrix_dict: Dict[str, Dict[str, float]],
    end: str,
    rng: random.Random,
    rate: float = 0.2,
    limit: float = 9999.0,
) -> List[str]:
    if rng.random() > rate or len(path) <= 2:
        return path[:]
    cut = rng.randint(0, len(path) - 2)
    cand = path[:cut] + random_valid_path(matrix_dict, path[cut], end, rng, limit=limit)
    valid = cand[-1] == end and len(cand) == len(set(cand)) and calculate_path_weight(cand, matrix_dict, limit) is not None
    return cand if valid else path[:]


def evolve_shortest_path(
    matrix_dict: Dict[str, Dict[str, float]],
    start: str,
    end: str,
    pop_size: int = 20,
    max_iter: int = 60,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.15,
    limit: float = 9999.0,
    seed: int = 42,
) -> Tuple[List[str], float, List[float]]:
    rng = random.Random(seed)
    population = [random_valid_path(matrix_dict, start, end, rng, limit=limit) for _ in range(pop_size)]
    best_path = population[0]
    best_weight = calculate_path_weight(best_path, matrix_dict, limit) or limit
    history: List[float] = []

    for _ in range(max_iter):
        fitnesses = [calculate_fitness(ind, matrix_dict, limit) for ind in population]
        for ind in population:
            w = calculate_path_weight(ind, matrix_dict, limit)
            if w is not None and w < best_weight:
                best_weight, best_path = w, ind[:]
        history.append(best_weight)

        _, _, intervals = calculate_roulette_probabilities(fitnesses)
        next_pop = [best_path[:]]
        while len(next_pop) < pop_size:
            r1, r2 = rng.uniform(0, 100), rng.uniform(0, 100)
            p1 = next((ind for ind, (a, b) in zip(population, intervals) if a <= r1 <= b), best_path)
            p2 = next((ind for ind, (a, b) in zip(population, intervals) if a <= r2 <= b), best_path)
            c1, c2 = crossover_paths(p1, p2, end, rng) if rng.random() < crossover_rate else (p1[:], p2[:])
            next_pop.append(mutate_path(c1, matrix_dict, end, rng, mutation_rate, limit))
            if len(next_pop) < pop_size:
                next_pop.append(mutate_path(c2, matrix_dict, end, rng, mutation_rate, limit))
        population = next_pop
    return best_path, best_weight, history
