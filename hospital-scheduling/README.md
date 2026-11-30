# Hospital Scheduling with Simulated Annealing

This project builds a weekly work schedule for a hospital using **simulated annealing**, a randomized search method from probability. You don't need a computer science background to follow this page; every term is explained as it comes up.

---

## 1. The problem

The hospital is open 7 days a week. Each day has **3 shifts** of 8 hours each:

| Shift | Hours |
|---|---|
| Morning | 8 hours |
| Afternoon | 8 hours |
| Night | 8 hours |

That makes **21 shifts per week**. The schedule repeats every week, so Sunday night is followed by Monday morning.

**Staff:** 5 physicians (Dr1–Dr5) and 15 nurses (N1–N15).
**Requirement:** every shift needs **1 physician and 3 nurses**.

A **schedule** (written as *x*) is one complete answer to "who works which shift this week?" There are astronomically many possible schedules, far too many to check one by one, so we need a smarter way to search.

---

## 2. How we measure a "good" schedule: the score

We give every schedule a **score**. Good things add points and bad things subtract points. A higher score means a better schedule.

The rules came from class discussion. People in class disagreed on how much each rule should matter, so the weights here were chosen by asking **what matters most in a real hospital**. They are grouped into four tiers:

### Tier 1: Patient safety (heaviest penalties)
An understaffed shift can hurt patients. Each penalty here is larger than *all* the good things in Tier 4 combined, so the algorithm will never trade patient safety for staff comfort.

| Rule | Points |
|---|---|
| A shift with no physician | −100 per shift |
| A shift with fewer than 3 nurses | −60 per missing nurse |

### Tier 2: Staff safety and labor rules
| Rule | Points | Why |
|---|---|---|
| Working two shifts back to back (16 hours straight) | −25 each time | Fatigue causes medical errors |
| An employee working more than 40 hours/week | −15 per employee | Overtime costs money and causes burnout |
| A shift with more people than needed ("overstaffing") | −10 per extra person | Wasted labor cost; see section 6 for why this rule was necessary |

### Tier 3: Pay and fairness
| Rule | Points | Why |
|---|---|---|
| An employee working fewer than 30 hours/week | −8 per employee | Not enough income |
| Uneven workload (standard deviation of shifts per person) | −6 × std dev | Unequal loads cause resentment |

### Tier 4: Quality of life (bonuses, the plus in the class)
| Rule | Points | Why |
|---|---|---|
| A full Saturday **or** Sunday off | +1.5 per employee | Class definition |
| **Both** Saturday and Sunday off | +3 extra (4.5 total) | A whole weekend is much more useful (family, travel) |
| A block of 3+ consecutive days off | +3 each | Real rest |
| Working the same shift time on consecutive days | +1.5 each | Stable sleep cycle |
| A physician repeatedly working with the same nurse | +0.5 per repeat | Teamwork |
| Two nurses repeatedly working together | +0.3 per repeat | Teamwork |

**Total score = (sum of bonuses) − (sum of penalties).**

The number itself has no absolute meaning. It is only used to **compare** schedules. A random schedule scores around −200; our final schedules score around 180–200.

---

## 3. The algorithm: simulated annealing in 3 steps

### Step 1: Start with a random schedule
Each shift gets 1 random physician and 3 random nurses. This is almost certainly a bad schedule, and that's fine.

### Step 2: Propose a small change and decide whether to accept it (Metropolis rule)
Make one small change, for example swap one nurse on Tuesday night for another nurse. Compute how much the score changed: **Δscore** = new score − old score.

Accept the change with probability

$$P = \min\left(1,\ e^{\Delta\text{score}/T}\right)$$

- If the score **went up** (Δscore > 0), then e^(Δscore/T) > 1, so P = 1: **always accept**.
- If the score **went down** (Δscore < 0), then P is between 0 and 1: **sometimes accept**. The worse the change, the less likely it is to be accepted.

*Why accept bad changes at all?* Picture climbing mountains in fog. If you only ever step uphill, you get stuck on the first small hill you reach, a **local optimum**. Occasionally stepping downhill lets you cross a valley and find a taller mountain.

### Step 3: Slowly lower the temperature T
**T** (the "temperature") controls how willing we are to accept bad changes:

| Temperature | e^(Δscore/T) for a change that loses 10 points | Behavior |
|---|---|---|
| High (T = 1000) | e^(−0.01) ≈ 0.99 | Accepts almost everything and explores widely |
| Low (T = 1) | e^(−10) ≈ 0.00005 | Accepts almost only improvements and settles down |

We start hot (T = 20) and cool down to T = 0.05 over 60,000 steps. The name comes from metalworking: metal cooled slowly forms a strong, orderly structure.

**Connection to the class formula:** in class we wrote f(x) = e^(α·score(x)). Here **α = 1/T**. Raising α is the same as lowering the temperature.

---

## 4. The result

![annealing curve](annealing_curve.png)

How to read this plot:
- **Gray dashed line:** the temperature T, falling from 20 toward 0.
- **Blue line (current score):** the score of the schedule the algorithm is currently on. Early on, while the temperature is high, it jumps around and even drops to about −900, because bad changes are often accepted. As the temperature falls it climbs steadily and levels off.
- **Orange line (best score so far):** the best schedule seen so far. It can only go up. We keep it in case the search wanders away from a good schedule.

The final schedule has **zero violations in Tiers 1–3**. Every shift has exactly 1 physician and 3 nurses, everyone works 32 or 40 hours, and nobody works back to back.

---

## 5. What each file does

| File | What it is | How to use it |
|---|---|---|
| `hospital_schedule_sa.py` | **The main program.** Defines the weights, the scoring function, and the 3-step algorithm. Prints the final schedule and saves the plot. | `python3 hospital_schedule_sa.py` (about 30 seconds) |
| `annealing_curve.png` | The plot above, created by the main program. | Open it like any image. |
| `experiments.py` | **The comparison experiment.** Runs the algorithm with different settings to see which work best (see section 6). | `python3 experiments.py` (about 15 minutes) |
| `experiments.json` | **The raw output of the experiment**, a text file listing all 45 runs. Each line is `[configuration name, seed, final score, hard violations, extra staff, total people scheduled]`. | Open in any text editor. You normally don't need it, because `RESULTS.md` summarizes it. |
| `RESULTS.md` | **The summary of the experiment** in tables, with conclusions. | Read on GitHub. |
| `README.md` | This page. | |

You need Python 3 and one extra package for the plot: `pip install matplotlib`.

### Inside `hospital_schedule_sa.py`

| Part | What it does |
|---|---|
| `W = {...}` at the top | The weights from section 2. **To change how much a rule matters, change its number here.** Nothing else needs editing. |
| `score(x)` | Counts how many times each good or bad thing happens in schedule x, multiplies each count by its weight, and adds them up. |
| `random_schedule()` | Step 1. |
| `propose(x)` | Makes one small change. 70% of the time it **swaps** one person on a shift for another, which keeps the head count the same. 30% of the time it **adds or removes** one person. |
| `simulated_annealing()` | Steps 2 and 3: the main loop with the acceptance rule and the cooling. |

---

## 6. The experiment: which settings work best?

The algorithm has settings we chose somewhat arbitrarily, such as the starting temperature, the number of steps, and the 70/30 swap ratio. `experiments.py` tests whether those choices matter.

**Structure of the experiment:**
- **9 configurations.** Each changes one setting compared with the original (for example "cool faster" or "no overstaff penalty").
- **5 seeds per configuration.** A *seed* is the starting point of the random number generator. The same seed always gives exactly the same run, and a different seed gives a different random path. Running each configuration 5 times and averaging makes the comparison fair, so one lucky or unlucky run doesn't decide the conclusion.
- 9 × 5 = **45 runs** in total.
- **Same yardstick:** every final schedule is re-scored with the normal weights, so scores are directly comparable.

**Key findings** (full table in [RESULTS.md](RESULTS.md)):

| Configuration | Mean score | Takeaway |
|---|---|---|
| Original settings | 180.9 | Baseline |
| Cool slowly (150k steps) | **190.0** | Slower cooling finds better schedules, at the cost of more time |
| Cool fast (15k steps) | 171.2 | Too fast, so the search "freezes" early |
| No annealing (always greedy) | 161.4 | Gets stuck in local optima and even breaks hard rules. **This is why annealing matters.** |
| Mostly add/remove instead of swap | 166.2 | Wastes steps on changes that are usually rejected |
| **No overstaff penalty** | **−0.2** | The algorithm stuffs 16–19 extra people into shifts to collect "teamwork" bonuses |

The last row is an important lesson: **an optimization algorithm will exploit any loophole in the scoring rules.** The class rules penalized too *few* people on a shift but not too *many*, so the algorithm found a way to game the teamwork bonus. Adding the overstaff penalty closed the loophole.

**Caveat:** with only 5 runs per configuration, differences smaller than about 10 points are not reliable.

---

## 7. Choices we made that you could change

- **Weights.** These are judgment calls; edit `W` to try your own.
- **"Some shifts one day later"** (from the class list) was interpreted as *working the same shift time on consecutive days*.
- **The week wraps around:** Sunday night is followed by Monday morning, because the schedule repeats weekly.
