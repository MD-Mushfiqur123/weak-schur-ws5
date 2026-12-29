"""Exact CP-SAT solver for Weak Schur Number WS(5) at N=208 (OEIS A072842).
Partition {1..N} into 5 sum-free sets: no x + y = z with x < y in the same color.
"""
import json
import sys
import time
from ortools.sat.python import cp_model


def solve_weak_schur(n: int = 208, k: int = 5, workers: int = 4, time_limit: float = 19800.0, seed: int = 1):
    t0 = time.time()
    model = cp_model.CpModel()
    # c[i][col] == 1 iff integer i (1..n) has color col (0..k-1)
    c = [[model.NewBoolVar(f"c_{i}_{col}") for col in range(k)] for i in range(n + 1)]
    for i in range(1, n + 1):
        model.AddExactlyOne(c[i])

    # Symmetry breaking: 1 in color 0, 2 in color 0 or 1
    model.Add(c[1][0] == 1)
    for col in range(2, k):
        model.Add(c[2][col] == 0)

    # Weak Schur constraints: for 1 <= x < y, x + y <= n, not all three in same color
    for x in range(1, n + 1):
        for y in range(x + 1, n - x + 1):
            z = x + y
            for col in range(k):
                model.AddBoolOr([c[x][col].Not(), c[y][col].Not(), c[z][col].Not()])

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = workers
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.random_seed = seed
    status = solver.Solve(model)
    dt = time.time() - t0

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        part = {col: [] for col in range(k)}
        for i in range(1, n + 1):
            for col in range(k):
                if solver.Value(c[i][col]) == 1:
                    part[col].append(i)
        return "SAT", part, dt
    if status == cp_model.INFEASIBLE:
        return "UNSAT", None, dt
    return "UNKNOWN", None, dt


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    st, part, dt = solve_weak_schur(n=208, k=5, workers=4, time_limit=19800.0, seed=seed)
    out = {"n": 208, "k": 5, "seed": seed, "status": st, "time": round(dt, 3), "partition": part}
    fname = f"ws5_n208_seed{seed}.json"
    open(fname, "w", encoding="utf-8").write(json.dumps(out, indent=2))
    print(f"WS(5) N=208 seed={seed}: {st} ({dt:.2f}s)", flush=True)
