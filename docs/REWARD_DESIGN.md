# Reward for thrust and body-rate control

Use a first-arrival objective for the agile MC-NAV benchmark. The goal channel rewards
arrival and shapes progress. The safety channel charges for body contact and low
clearance. The effort channel applies a small cost to abrupt changes in the applied
thrust and body-rate commands. Use the same three raw channels and fixed unit weights
across the controlled critic comparison. Implemented in `src/env/acro.py`. [Benchmark task](BENCHMARK_PLAN.md#2-d-nav-reference-and-agile-benchmark-task)

## Agile pilot

Use `REWARD_PRESET=agile scripts/run_group.sh mc_sum 0` on the lab for a fresh pilot.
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

## Legacy reward rationale

The shaping cancels in every complete return, so what decides is arrival against crash. With arrival
30 and crash 7, trying for the goal beats hovering from about 16% success on (arrival after 10 s,
crash after 5 s), and a crash still costs more than all running costs it ends. If the arrival share is
too small, the policy learns to loiter.

## Legacy preset

Start the pilot at 50 Hz (`dt = 0.02 s`) with a 0.5 m goal radius. Let `d` be the 3-D
distance from vehicle center to goal center and `c` the minimum signed surface clearance
of the attitude-dependent body over the checked transition. Clearance is zero at contact.
Use static and moving obstacle geometry and room boundaries at the corresponding
physics times. Validate the contact sampling against rapid translation and rotation.
Use the same physical outcome for rewards, resets and evaluation, with contact taking
precedence over arrival.

| Channel | Per-transition reward | Starting values |
|---|---|---|
| Goal | `30 * arrived + γ * Φ(next) - Φ(current) - 0.15 * dt` | `Φ = 0.40 * (70 - clamp(d, 0, 70))` with `d` in meters. Set `Φ(next) = 0` at success or collision. |
| Safety | `-7 * hit - 0.15 * dt * q²` | `q = clamp(1 - c / 0.45 m, 0, 1)`. Use the same body-clearance band for static, moving and room surfaces. |
| Effort | `-0.05 * dt * mean(z_i²)` | `z_i = clamp(abs(Δu_i) / (s_i * dt), 0, 1)` for thrust and the three body rates. Each `s_i` crosses the full command range in 0.1 s. |

Changes are measured on the action, where both halves of the thrust range and every rate range
have unit width, before motor mixing. The previous command at reset is hover with zero rates. A
steady bank or a steady roll costs nothing. Log body rates, tracking and rotor saturation to see
whether the regularizer delays needed maneuvers.

The 70 m bound covers the diagonal of a 40 m cube. Check it against the training and
development room dimensions before freezing the preset. The cost band extends 0.45 m
from the body surface and replaces a center-based velocity-task margin. Check the
clearance distribution for feasible tight passages, and check for repeated clipping of
the slew cost in maneuvers the controller can track.

Start with `γ ≈ 0.9988` at 50 Hz. This preserves the discount in physical time of
`γ = 0.997` at 20 Hz through `γ_new = γ_old^(dt_new / dt_old)`. A reward 10 s away
retains about 55% of its weight. Use the PPO goal discount for shaping and freeze
`gae_lambda` separately during the reward comparisons. Pilot a 20 s evaluation cap.
At a training time-cap reset, bootstrap from the pre-reset observation with its
physical next-state potential and cut the GAE trace. At contact or arrival, the next
potential and bootstrap are zero. [PPO masks](../src/learn/ppo.py#L20)

## Incentive checks

- **Arrival beats loitering.** Arrival pays once. Waiting costs time and has nonpositive
  shaping at unchanged distance. A successful transition earns at least
  `30 - 28 - 0.007 = 1.993` under the proposed unit weights.
- **Collision costs more than the running costs it can avoid.** The combined time,
  proximity and slew costs are at most `0.007` per step. At `γ ≈ 0.9988` their
  entire discounted tail is about 5.8, below the 7-point collision penalty.
  From the same state, a collision-free continuation has higher scalar return than
  immediate collision. Recompute this bound if the timestep, discount or costs change.
  Measure outcomes directly for methods with channel normalization or gradient surgery.
- **Progress shaping gives no lasting discounted return for circling.** Its discounted
  sum telescopes to `-Φ(start) + γ^T * Φ(end)`. At genuine termination it depends only
  on the start. At a training truncation the shaped bootstrap accounts for the residual.
  Raw undiscounted episode returns have different semantics. If feasible detours still
  cause learned policies to stall, test static-geodesic shaping as a separate follow-up.
  [Ng, Harada and Russell, 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)

## Validation before benchmark runs

1. **Controller and reward fixtures in lab Docker.** Check neutral hover and the
   signs, limits and tracking of body rates. Replay straight arrival,
   hover outside the goal, an approach–retreat loop, a banked detour, rapid recovery,
   a brief yield to moving traffic, fast contact between policy ticks, a
   collision-and-goal tie and a time-cap reset. Verify the terminal masks, one-shot
   rewards, cost bounds and bootstrap. Check that matched scalar and per-channel
   value estimates give matching summed targets on identical transitions.
2. **Paired scalar PPO pilot.** Use body-rate-controlled `single` for all arms. Keep maps,
   controller, seeds and transition budgets fixed. Compare the full candidate with
   shaping removed and then with the slew penalty removed, changing one component
   at a time. Run a separate matched discount comparison if the learning horizon is
   in question. Use identical development routes and obstacle phases at each checkpoint.
   Include tight and traffic-blocked scenes before choosing the reward and evaluation cap.
3. **Decide from flight outcomes.** Compare paired success, timeouts, closest-goal
   distance for timeouts, collisions by surface, near misses and time to arrival.
   Inspect banked turns and recovery for excessive tracking error or saturation.
   Apply the benchmark margins to success and collision changes. Freeze the control
   settings, reward and discount before comparing critics. Keep test maps locked
   until the benchmark is frozen. [Benchmark metrics and contrasts](BENCHMARK_PLAN.md#7-evaluation-and-statistics)
