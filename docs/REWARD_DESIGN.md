# Reward for Thrust and Body-Rate Control

The agile pilot uses the existing body-rate controller and the single `mc_sum` learner.
The environment reports goal, safety and effort reward in that order. The learner sums
the raw channel advantages before one joint normalization. [Reward Implementation](../src/env/acro.py)

## Agile pilot

Use `STOP=1000 scripts/run_group.sh mc_sum 0` on the lab for a fresh pilot.
This preset uses a 20 s terminal deadline with remaining time in the policy observation.
Its one-shot payouts are +55 for first entry, −15 for contact, and −9 for an expired
deadline. Contact takes precedence over arrival. The time cost is 0.15 per second.

At surface clearance `c`, the proximity cost per second is
`0.60 * clamp(1 − c / 0.65, 0, 1)³`. This is 0.36 at 0.10 m, about 0.094 at 0.30 m,
and zero from 0.65 m onward. The same band applies to obstacle and room surfaces.
The effort channel adds a measured jerk cost of `0.10 * j² / (j² + 30²)` per second,
with world-frame jerk magnitude `j` in m/s³ at 50 Hz and the first interval skipped.
Command slew costs up to 0.05 per second.

All running costs together are capped at 0.018 per tick. With the common discount of
0.9988, the most expensive collision-free timeout from the same state costs at most
13.20, compared with at least 15 for an immediate collision. Any valid arrival within
20 s has higher scalar return than waiting to the deadline, even after accounting for
the maximum running costs. Potential shaping cancels for all three terminal outcomes.
The PPO actor can still learn to loiter when it rarely finds success, and normalization
or gradient surgery can change the effective incentives. Review early crashes, timeout
progress, contact and clearance, plus jerk on successful flights in the pilot.
[Pilot sequence and caveats](AGILE_FLIGHT_PLAN.md#reward-and-episode-semantics)

## Validation

Verify arrival, contact and deadline masks with the lab Docker fixtures. On matched
development routes, check early crashes, open-space loitering, timeout progress and
jerk by outcome. Use the [Agile Flight Plan](AGILE_FLIGHT_PLAN.md#reward-hacking-checks)
for the operating thresholds and the powered-descent comparison.

The first benchmark's reward design is in the
[iteration 1 archive](https://github.com/Ritabrata-Chakraborty/MC-NAV/blob/main/docs/REWARD_DESIGN.md).
