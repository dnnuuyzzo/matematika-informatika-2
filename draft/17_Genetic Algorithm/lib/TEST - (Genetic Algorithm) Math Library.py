import importlib
import sys
from pathlib import Path

LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

ga = importlib.import_module("LIBRARY - (Genetic Algorithm) Math Library")


def run_tests() -> None:
    matrix = {
        "A": {"B": 6, "E": 1},
        "B": {"A": 6, "D": 2, "C": 2},
        "C": {"B": 2, "D": 1},
        "D": {"B": 2, "E": 1, "C": 1},
        "E": {"A": 1, "D": 1},
    }
    path = ["A", "E", "D", "C"]
    w = ga.calculate_path_weight(path, matrix)
    f = ga.calculate_fitness(path, matrix)
    t = ga.fitness_to_time_ms(f)
    assert w == 3.0 and f == 9996.0 and t == 3.0
    assert ga.calculate_path_weight(["A", "C"], matrix) is None

    tot, probs, intervals = ga.calculate_roulette_probabilities([10.0, 30.0, 60.0])
    assert tot == 100.0 and probs == [10.0, 30.0, 60.0] and intervals[-1][1] == 100.0

    rate, sec = ga.calculate_ftp_metrics(4.0, 164.0)
    assert rate == 12800.0 and abs(sec - 13.12) < 0.05

    best_p, best_w, hist = ga.evolve_shortest_path(matrix, "A", "C", pop_size=12, max_iter=20, seed=42)
    assert best_p[0] == "A" and best_p[-1] == "C" and best_w == 3.0 and len(hist) == 20
    print("[PASS] Seluruh pengujian Genetic Algorithm Math Library berhasil.")


if __name__ == "__main__":
    run_tests()
