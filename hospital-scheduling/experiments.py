"""Compare simulated-annealing settings: several seeds per configuration. Five seeds in total"""
import random, statistics, sys, json
from multiprocessing import Pool
import hospital_schedule_sa as m

CONFIGS = {
    "baseline (T 20->0.05, 60k steps, swap 70%)": dict(),
    "low start T (T 2->0.05)":                     dict(T_start=2.0),
    "high start T (T 100->0.05)":                  dict(T_start=100.0),
    "fast cooling (15k steps)":                    dict(steps=15000),
    "slow cooling (150k steps)":                   dict(steps=150000),
    "greedy (T fixed ~0.05)":                      dict(T_start=0.05, T_end=0.0499),
    "swap 30% / add-remove 70%":                   dict(swap=0.3),
    "swap 95% / add-remove 5%":                    dict(swap=0.95),
    "no overstaff penalty":                        dict(no_over=True),
}
SEEDS = [1, 2, 3, 4, 5]

def run(args):
    name, seed = args
    c = dict(CONFIGS[name])
    m.SWAP_P = c.pop("swap", 0.7)
    if c.pop("no_over", False):
        m.W["overstaff"] = 0.0
    random.seed(seed)
    best, s, _ = m.simulated_annealing(**c)
    m.W["overstaff"] = 10.0
    _, d = m.score(best, details=True)
    # re-score with the normal weights so every config is judged by the same rule
    s_true, _ = m.score(best, details=True)
    hard = d["no_physician"] + d["few_nurses"] + d["back_to_back"] + d["over_40h"] + d["under_30h"]
    staffed = sum(sum(best[e][k] for e in range(m.N_EMP)) for k in range(m.N_SHIFTS))
    return name, seed, s_true, hard, d["overstaff"], staffed

if __name__ == "__main__":
    jobs = [(n, sd) for n in CONFIGS for sd in SEEDS]
    with Pool() as p:
        res = p.map(run, jobs)
    json.dump(res, open("experiments.json", "w"), indent=1)
    for r in res: print(r)
