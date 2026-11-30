"""
Hospital weekly schedule via Simulated Annealing (Metropolis algorithm).

Setup:
  - 7 days x 3 shifts (morning / afternoon / night, 8h each) = 21 shifts per week
  - 5 physicians, 15 nurses based on the class discussion
  - Each shift needs 1 physician + 3 nurses
  - The schedule repeats every week, so Sunday is followed by Monday (cyclic)

Algorithm:
  1. Start with a random schedule
  2. Propose a small change (add/remove one person from one shift, or swap two people)
     Accept with probability P = min(1, exp(delta_score / T))
  3. Slowly lower T (= 1/alpha) so the schedule settles into a good one
"""

import math
import random
import statistics

random.seed(0)

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SHIFT_NAMES = ["Morning", "Afternoon", "Night"]
N_DAYS, N_SHIFTS_PER_DAY = 7, 3
N_SHIFTS = N_DAYS * N_SHIFTS_PER_DAY          # 21
N_PHYS, N_NURSE = 5, 15
EMPLOYEES = [f"Dr{i+1}" for i in range(N_PHYS)] + [f"N{i+1}" for i in range(N_NURSE)]
N_EMP = len(EMPLOYEES)
PHYS = range(0, N_PHYS)
NURSES = range(N_PHYS, N_EMP)
HOURS = 8
SWAP_P = 0.7   # share of proposals that swap a person (rest add/remove one)

# ---------------- weights, ranked by real-world importance ----------------
# Tier 1 - patient safety: an unstaffed shift can hurt patients, so it must
#          outweigh every comfort reward combined.
# Tier 2 - staff safety / labor rules: 16h straight causes fatigue errors;
#          >40h means overtime pay and burnout.
# Tier 3 - pay and fairness: <30h means not enough income; uneven loads cause resentment.
# Tier 4 - quality of life: nice to have, but never worth breaking tiers 1-3.
W = {
    # Tier 1
    "no_physician":   100.0,   # per shift with no physician
    "few_nurses":      60.0,   # per missing nurse in a shift (< 3)
    # Tier 2
    "back_to_back":    25.0,   # two consecutive 8h shifts (16h straight)
    "over_40h":        15.0,   # per employee working > 40 h
    "overstaff":       10.0,   # extra people beyond 1 phys / 3 nurses (wasted labor cost)
    # Tier 3
    "under_30h":        8.0,   # per employee working < 30 h
    "std_shifts":       6.0,   # std dev of number of shifts per employee
    # Tier 4 (good things, +)
    "weekend_day_off":  1.5,   # Saturday OR Sunday fully off (class definition)
    "weekend_off":      3.0,   # bonus on top: BOTH Sat + Sun off (time with family / travel)
    "three_days_off":   3.0,   # each block of >=3 consecutive days off (real rest)
    "same_shift_next":  1.5,   # same shift time on consecutive days (stable sleep cycle)
    "phys_nurse_team":  0.5,   # physician repeatedly with the same nurse (teamwork)
    "nurse_partner":    0.3,   # nurse repeatedly with the same nurse
}

def shift_index(day, s):
    return day * N_SHIFTS_PER_DAY + s

def random_schedule():
    """x[e][k] = 1 if employee e works shift k."""
    x = [[0] * N_SHIFTS for _ in range(N_EMP)]
    for k in range(N_SHIFTS):
        x[random.choice(PHYS)][k] = 1
        for n in random.sample(list(NURSES), 3):
            x[n][k] = 1
    return x

def score(x, details=False):
    d = {key: 0.0 for key in W}

    for e in range(N_EMP):
        row = x[e]
        n_shifts = sum(row)
        hours = n_shifts * HOURS
        if hours > 40: d["over_40h"] += 1
        if hours < 30: d["under_30h"] += 1

        works_day = [any(row[shift_index(day, s)] for s in range(3)) for day in range(N_DAYS)]

        # >=3 consecutive days off (cyclic week), count each block once
        if not any(works_day):
            d["three_days_off"] += 1
        else:
            start = works_day.index(True)
            run = 0
            for i in range(1, N_DAYS + 1):
                if not works_day[(start + i) % N_DAYS]:
                    run += 1
                else:
                    if run >= 3: d["three_days_off"] += 1
                    run = 0

        # whole weekend off
        if not works_day[5] or not works_day[6]:
            d["weekend_day_off"] += 1
        if not works_day[5] and not works_day[6]:
            d["weekend_off"] += 1

        for k in range(N_SHIFTS):
            if row[k]:
                # back-to-back: next shift in time (cyclic)
                if row[(k + 1) % N_SHIFTS]:
                    d["back_to_back"] += 1
                # same shift time the next day
                if row[(k + 3) % N_SHIFTS]:
                    d["same_shift_next"] += 1

    # per-shift staffing
    for k in range(N_SHIFTS):
        p = sum(x[e][k] for e in PHYS)
        n = sum(x[e][k] for e in NURSES)
        if p == 0: d["no_physician"] += 1
        if n < 3: d["few_nurses"] += 3 - n
        d["overstaff"] += max(0, p - 1) + max(0, n - 3)

    # teams: reward repeated pairings (count - 1 for each pair that meets >= 2 times)
    for a in PHYS:
        for b in NURSES:
            c = sum(x[a][k] & x[b][k] for k in range(N_SHIFTS))
            d["phys_nurse_team"] += max(0, c - 1)
    for i, a in enumerate(NURSES):
        for b in list(NURSES)[i + 1:]:
            c = sum(x[a][k] & x[b][k] for k in range(N_SHIFTS))
            d["nurse_partner"] += max(0, c - 1)

    d["std_shifts"] = statistics.pstdev(sum(r) for r in x)

    good = ["weekend_day_off", "three_days_off", "same_shift_next", "weekend_off", "phys_nurse_team", "nurse_partner"]
    total = sum((W[k] if k in good else -W[k]) * v for k, v in d.items())
    return (total, d) if details else total

def propose(x):
    """Small change: either swap who works a shift, or toggle one assignment."""
    y = [r[:] for r in x]
    k = random.randrange(N_SHIFTS)
    group = PHYS if random.random() < 0.25 else NURSES
    if random.random() < SWAP_P:
        on = [e for e in group if y[e][k]]
        off = [e for e in group if not y[e][k]]
        if on and off:
            a, b = random.choice(on), random.choice(off)
            y[a][k], y[b][k] = 0, 1
            return y
    e = random.choice(list(group))
    y[e][k] ^= 1
    return y

def simulated_annealing(steps=60000, T_start=20.0, T_end=0.05):
    x = random_schedule()
    s = score(x)
    best, best_s = x, s
    history = []
    global curve
    curve = []
    for t in range(steps):
        T = T_start * (T_end / T_start) ** (t / steps)   # geometric cooling
        y = propose(x)
        sy = score(y)
        delta = sy - s
        # Metropolis: P = min(1, exp(delta / T))
        if delta >= 0 or random.random() < math.exp(delta / T):
            x, s = y, sy
            if s > best_s:
                best, best_s = x, s
        if t % 100 == 0:
            curve.append((t, T, s, best_s))
        if t % 5000 == 0:
            history.append((t, round(T, 3), round(s, 2), round(best_s, 2)))
    return best, best_s, history

def print_schedule(x):
    print(f"{'':10}" + "".join(f"{d:>22}" for d in DAYS))
    for s in range(3):
        cells = []
        for day in range(N_DAYS):
            k = shift_index(day, s)
            cells.append(",".join(EMPLOYEES[e] for e in range(N_EMP) if x[e][k]))
        print(f"{SHIFT_NAMES[s]:10}" + "".join(f"{c:>22}" for c in cells))
    print("\nHours per employee:")
    print("  " + "  ".join(f"{EMPLOYEES[e]}:{sum(x[e])*HOURS}" for e in range(N_EMP)))

def plot_curve(curve, path="annealing_curve.png"):
    """Score and temperature vs. step: shows the random walk early and the settling later."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [c[0] for c in curve]
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(steps, [c[2] for c in curve], color="#4C78A8", lw=1, label="current score")
    ax1.plot(steps, [c[3] for c in curve], color="#F58518", lw=2, label="best score so far")
    ax1.set_xlabel("step")
    ax1.set_ylabel("score")
    ax2 = ax1.twinx()
    ax2.plot(steps, [c[1] for c in curve], color="gray", ls="--", lw=1.5, label="temperature T")
    ax2.set_ylabel("temperature T")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right")
    ax1.set_title("Simulated annealing: hospital schedule")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"\nSaved plot to {path}")

if __name__ == "__main__":
    start = random_schedule()
    print("Random start score:", round(score(start), 2))
    best, best_s, hist = simulated_annealing()
    print("\nstep   T      current  best")
    for h in hist:
        print(f"{h[0]:>6} {h[1]:>6} {h[2]:>8} {h[3]:>8}")
    total, d = score(best, details=True)
    print(f"\nFinal best score: {total:.2f}")
    print("Breakdown:", {k: round(v, 2) for k, v in d.items()})
    print()
    print_schedule(best)
    plot_curve(curve)
