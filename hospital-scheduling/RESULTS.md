# Parameter comparison results

Each configuration was run with 5 random seeds (1–5). Every final schedule is scored by the **same** normal weights (`W` in `hospital_schedule_sa.py`), so the scores are directly comparable. Reproduce with `python3 experiments.py`.

"Hard violations" counts the total across all 5 runs of: shifts with no physician, missing nurses, back-to-back shifts, employees over 40 h, and employees under 30 h.

| Configuration | Mean score | Std dev | Min | Max | Hard violations | Extra staff per run |
|---|---|---|---|---|---|---|
| Baseline (T 20 → 0.05, 60k steps, swap 70%) | 180.9 | 9.0 | 165.9 | 190.2 | 0 | 0 |
| Low start T (T 2 → 0.05) | 186.0 | 4.9 | 181.0 | 192.0 | 0 | 0 |
| High start T (T 100 → 0.05) | 179.0 | 5.0 | 172.7 | 186.9 | 0 | 0 |
| Fast cooling (15k steps) | 171.2 | 7.0 | 165.6 | 185.0 | 0 | 0 |
| **Slow cooling (150k steps)** | **190.0** | 5.1 | 186.9 | **200.0** | 0 | 0 |
| Greedy (T fixed ≈ 0.05, no annealing) | 161.4 | 8.1 | 148.1 | 170.1 | **2** | 0 |
| Swap 30% / add-remove 70% | 166.2 | 6.2 | 158.0 | 174.1 | 0 | 0 |
| Swap 95% / add-remove 5% | 184.1 | 2.9 | 180.7 | 189.4 | 0 | 0 |
| **No overstaff penalty** | **−0.2** | 14.2 | −12.4 | 23.7 | **4** | **16–19** |

## What the results show

1. **Annealing beats greedy search.** With the temperature held near 0 (accepting almost only improvements), the mean score drops from 180.9 to 161.4 and hard violations appear. Without a hot phase, the search gets stuck in local optima. This is the reason for step 3.
2. **Cooling more slowly works best.** With 150k steps the mean rises to 190.0 and the best run reaches 200. With only 15k steps the mean falls to 171.2: cooling too fast is like quenching metal, and the search freezes in a mediocre schedule. The cost is time: 150k steps take about 2.5 times as long.
3. **The starting temperature matters less than expected.** Starting at T = 2 (mean 186.0) did slightly better than T = 20 (180.9) or T = 100 (179.0). Very high temperatures waste the early steps wandering at random. On this problem a moderate start is enough to escape local optima.
4. **Mostly swaps is better.** Swaps keep each shift's head count fixed and fine-tune who works with whom. With 70% add/remove moves the mean falls to 166.2, because most of those moves break staffing and are rejected, which wastes steps. Raising swaps to 95% gave 184.1 and the most consistent results (std dev 2.9).
5. **The overstaff penalty is necessary (this confirms the earlier prediction).** Without it, the algorithm puts 16–19 extra people on shifts (100–103 people across 21 shifts instead of 84) to collect "fixed partner" rewards. Scored by the normal rules, this falls to about 0 and causes 4 hard violations, mainly people working over 40 hours. This is a classic case of **the algorithm exploiting a loophole in the scoring function**.

## What you should pay attention to

- 5 seeds per configuration is a small sample. The baseline's std dev is 9, so differences under about 10 points (for example baseline vs. high start T) are not reliable.
- The weights themselves were chosen by judgment. These experiments only compare *how well the search works*, not *what counts as a good schedule*.
