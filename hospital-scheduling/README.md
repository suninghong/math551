# Hospital scheduling with simulated annealing

Weekly schedule for 5 physicians and 15 nurses: 7 days × 3 eight-hour shifts, and each shift needs 1 physician and 3 nurses.

1. Start from a random schedule.
2. Metropolis step: propose a small change and accept it with probability `P = min(1, exp(Δscore / T))`.
3. Simulated annealing: lower T (that is, raise α = 1/T) so the schedule settles into a good one.

The weights are in `W` at the top of the script and are grouped into four tiers: patient safety, staff safety, pay and fairness, and quality of life.

```
pip install matplotlib
python3 hospital_schedule_sa.py
```

![annealing curve](annealing_curve.png)
