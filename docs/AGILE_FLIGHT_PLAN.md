# Agile Flight Plan

Start with **one new training run**. Compare `mc_sum` with the implemented `agile`
preset against the completed `legacy` `mc_sum` run. Use the same controller, maps,
development routes, seed, PPO settings and transition budget. This tests the reward
and deadline package on the strongest working baseline in the copied results. If it
produces reliable, smoother arrivals but seldom completes a full powered inversion,
add one demonstration warm-start on the same method. The legacy critic and
gradient-combination ablations already inform the choice of baseline.

## Evidence From the Completed Ablations

The table uses copied seed-0 development logs. Late success averages updates 4,000
through 5,000, where the same 160 routes are flown at each of five checkpoints.

| Completed Legacy Method | Late Success | Final Development Result |
| --- | ---: | --- |
| `mc_sum` | 65.6% | 101/160 arrivals |
| `ensemble_mean` | 56.0% | 90/160 arrivals |
| `mc_ensemble` | 51.8% | 85/160 arrivals |
| `ensemble_min` | 48.6% | 78/160 arrivals, 25 timeouts |
| `mc_wide` | 47.4% | 74/160 arrivals |
| `single` | 43.6% | 63/160 arrivals |
| `mc_gamma` | 38.2% | 59/160 arrivals |
| `single_wide` | 0% | 145/160 timeouts |
| `mc_lagrange` | 0% | 159/160 timeouts |
| `mc_norm`, `mc_norm_gamma`, `mc_loss_sum`, `mc_pcgrad` | 0% each | 160/160 collisions each |
| `dnav` | 0% | 156/160 collisions |

At the same 40.96 million transitions, `mc_norm`, `mc_loss_sum` and `mc_pcgrad`
each completed more than 560,000 training episodes, largely through early crashes.
`mc_sum` completed 116,118 episodes and logged 49,746 arrivals. The copied CAGrad,
MGDA and UPGrad evaluations are partial and show zero arrivals through updates 3,000,
2,750 and 1,250 respectively. ConFIG has no copied evaluation in this snapshot.
These results justify a practical baseline choice. They leave the mechanism behind
each collapse and the ranking across seeds open. [Run Record](../HANDOFF.md)
[Actor Advantage Reduction](../src/learn/ppo.py#L208)

The instrumented legacy `mc_sum` replay at update 5,000 had 101/160 arrivals, with
median RMS jerk of 78.0 m/s³ and median peak jerk of 245.9 m/s³ among arrivals.
None of the 35 arrivals with a goal at least 5 m lower registered a powered
inversion. The `agile` preset has passed an Isaac smoke run according to the handoff.
Its effect on flight quality and arrival still needs the paired pilot.
[Legacy Motion Replay](https://github.com/Ritabrata-Chakraborty/MC-NAV/blob/main/results/agile_monitoring_preview/mc_sum_dev_05000.json)
[Agile Smoke Run Record](../HANDOFF.md)

## Reward and Episode Semantics

Use the opt-in `agile` preset as implemented for the first comparison. Score first
entry into the goal within 20 s, with the remaining time exposed to the actor.
Arrival pays once. Contact takes precedence over arrival, and contact or arrival
takes precedence over deadline expiry. All three outcomes end the episode with zero
next potential and zero value bootstrap. Ordinary PPO rollout boundaries bootstrap
from the physical next state. [Preset](../config.py#L61)
[Reward Implementation](../src/env/acro.py#L69) [GAE Masks](../src/learn/ppo.py#L20)

| Reward Term | Agile Preset |
| --- | --- |
| First arrival | +55 |
| Body contact | −15 |
| Deadline expiry | −9 |
| Elapsed time | −0.15/s |
| Proximity | Up to −0.60/s using the cubic penalty below |
| Translational jerk | Up to −0.10/s, half maximum at 30 m/s³ |
| Command slew | Up to −0.05/s |

**Make close passes expensive.** For minimum signed clearance `c` from the body
surface, charge `0.60 × clamp(1 − c/0.65, 0, 1)³` per second. This costs 0.363
at 0.10 m, 0.094 at 0.30 m and 0.007 at 0.50 m. It reaches zero at 0.65 m.
Use the same distance law for static obstacles, moving obstacles and room surfaces.
Inspect feasible tight passes and clearance over time. If an overly wide band blocks
the only practical corridor, adjust its width while preserving the steep rise close
to contact. [Reward Design](REWARD_DESIGN.md#agile-pilot)

**Reward smooth motion.** Charge bounded translational jerk measured as the change
in world-frame acceleration per second at 50 Hz. Skip the first interval, where
there is no previous acceleration sample. Keep the small command-slew cost to catch
oscillatory commands attenuated by rotor lag. Evaluate raw jerk in physical units,
including the high tail, and inspect the flip, braking and recovery separately.
Accept smoother motion only alongside useful progress, appropriate clearance and
reliable arrival. [Motion Measurement](../src/env/nav_env.py#L110)

### Reward Hacking Checks

| Failure Mode | Check Before Advancing |
| --- | --- |
| Crash early to skip costs | Replay immediate and delayed collisions from the same states as a collision-free timeout. At 50 Hz and `γ = 0.9988`, the maximum discounted timeout cost over the 20 s horizon is 13.20, including peak running costs every tick. Immediate contact costs at least 15. Recompute the bound whenever a cost, discount or horizon changes. |
| Hover or creep to avoid collision | Compare deliberate hover with a feasible arrival from the same start. Even an arrival at the last tick earns at least 6.09 before the common start-potential offset, with maximum running costs charged. Count open-space low-speed time, poor-progress timeouts and success by deadline together. A brief yield that ends in a safe arrival is legitimate. |
| Farm progress or motion | Keep `γΦ(next) − Φ(current)` with zero potential at all genuine terminals. Replay approach–retreat loops and circling to check the full discounted return. Award progress through arrival and time, with inversion, speed and throttle measured as diagnostics. |
| Clip a surface or dive through the goal into a wall | Check near-miss and fast goal-crossing traces against actual physics substeps with the obstacle pose at each sampled time. The current detector checks goal entry at the control-step endpoint and contact at the endpoint and an interpolated midpoint. Add a short recovery replay after goal entry on steep routes as a diagnostic of the maneuver. |

The scalar bound assumes one common discount and fixed raw channel weights. `mc_sum`
combines the raw advantages before one joint normalization. Per-channel normalization
and shortened safety horizons can change those incentives, so the legacy variants
give context for the baseline choice. A scalar payout check does not guarantee a
learned policy will attempt routes it rarely completes. Use the paired evaluations
to check for both crash-to-end and loitering, and use feasible training starts or
demonstrations when exploration is the limiting factor.
[Event Detection](../src/env/nav_env.py#L101)
[Actor Advantage Reduction](../src/learn/ppo.py#L208)
[Ng, Harada and Russell, *Policy Invariance Under Reward Transformations*](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)
[Pardo et al., *Time Limits in Reinforcement Learning*](https://proceedings.mlr.press/v80/pardo18a.html)

## Qualify the 180° Powered Descent

Downward thrust means a **full 180° roll or pitch from upright**, followed by applying
collective while body +z points toward the ground. Gravity stays downward. The two
accelerations add during the inverted powered phase. Start recovery early enough to
redirect thrust and brake before hitting the floor or an obstacle. Use ≥170° as the
measurement tolerance around the 180° target. Qualify the full sequence on traces
from upright through inversion, downward thrust and recovery. The current
`powered_dive_s` counter is a screening proxy requiring near-inversion, downward
velocity and vertical acceleration more downward than gravity by 2 m/s².
[Motor Model](../src/env/hummingbird.py#L13)
[Powered Descent Counter](../src/env/nav_env.py#L161)

Find steep, clear descents in the existing maps with verified rotation and braking
space. Replay one powered-inverted teacher against the fastest feasible upright
drop or banked descent on the same starts and goal. Compare first-entry time,
minimum clearance, jerk and recovery. Use the powered maneuver where it wins that
comparison. A moving obstacle or a short drop can make the banked or upright line
preferable. This is a controller replay comparison, with zero new PPO arms.

Use time-scaled splines or a corridor as a seed for a feasible trajectory, with an
explicit attitude and motor-limited body-rate/thrust schedule for the flip. Capture
the actual 50 Hz simulator observations and pre-mixer commands for imitation, plus
the pose, rates, rotor state and recovery margin for replay. Balance the demonstration
data across entry, inversion and recovery. Use training maps for fitting, and give
the student its existing observation interface. Score the cloned actor in closed
loop before PPO fine-tuning. [Deep Drone Acrobatics](https://arxiv.org/pdf/2006.05768)
[Learning High-Speed Flight in the Wild](https://rpg.ifi.uzh.ch/AgileAutonomy.html)
[Time-Optimal Planning for Quadrotor Waypoint Flight](https://arxiv.org/pdf/2108.04537)

## Minimal Run Sequence

1. **Reuse the baseline and qualify the measurement.** Use the existing `legacy`
   `mc_sum` checkpoints. Re-fly matched checkpoints with the current evaluator
   where motion fields are missing. Use the same development route IDs, starts,
   goals and obstacle phases, and repeat a fixed checkpoint to measure Isaac
   variability. Verify the reward fixtures and confirm from the traces that the
   teacher reaches full inversion before applying downward thrust.
2. **Train `mc_sum` with the `agile` preset.** Screen at 500 and 1,000 updates on
   the existing 5,000-update schedule, with development checkpoints every 250.
   A zero-success checkpoint alone is weak evidence early on. Pause if repeated
   checkpoints show near-total early crashes or mostly stagnant timeouts with
   flat original-goal progress. Carry a viable run through the all-density phase
   and compare equal-transition checkpoints, using the late five-checkpoint window
   as the primary result. Interpret the effect at the level of the combined preset,
   including its clock input.
3. **Add at most one targeted training comparison for the observed bottleneck.**
   If the run arrives reliably and the teacher qualifies a faster recovered
   inversion that PPO rarely discovers, compare the same `agile` `mc_sum` with
   one behavior-cloned warm-start. Match the PPO transition budget and reset mix,
   and report demonstration cost. If the first run instead rarely sees feasible
   arrivals, prioritize one on-policy reset comparison using short feasible routes
   and reference states from training maps, with normal full starts making up
   75% of resets. If the run succeeds but a specific cost blocks safe braking or
   a feasible tight pass, test only that coefficient against the existing run
   and repeat the reward checks. Avoid crossing these interventions.

**Conditional extensions.** Extra episodes are useful when they add successful
approaches or recovery experience. Extend a working agile run to 7,500 updates only
if late matched results are still improving and the question is training time.
This adds 20.48 million transitions. Preserve its full state and curriculum timing
using a separately specified stop budget. Plain `--updates 7500` would shift the
density transition from update 3,750 to 5,625. Keep the 20 s deadline unless
collision-free near misses cluster near the deadline on verified routes. Treat
HER as a separate goal-conditioned off-policy study only if useful contact-free
progress becomes common while assigned-goal arrivals still plateau after the
targeted pilot. [Curriculum Schedule](../config.py)
[Resume Checks](../src/learn/train.py#L49) [HER Decision](https://github.com/Ritabrata-Chakraborty/MC-NAV/blob/main/docs/BENCHMARK_PLAN.md#6-her-decision)

Spend any additional comparison budget on paired repeatability of the selected
result. The agile question needs `mc_sum` with two reward presets, with one targeted
follow-up when warranted. The broader critic, width, ensemble, discount and
gradient-combination results belong to the legacy benchmark.

## Monitoring and Plot Titles

Use one paired development figure set across checkpoints, with the following
titles. Capitalize the first letter of every noun in every figure and panel title,
including nouns within hyphenated compounds, and preserve acronyms such as RMS,
PPO and KL. The current motion plots are a starting point. The proposed per-tick
diagnostics and stratified plots require additional logging or analysis.
[Existing Plot Fields and Titles](../src/draw/plot.py#L51)
[Development Evaluator](../src/tests/evaluate.py)

| Figure Title | Measures and Breakdowns |
| --- | --- |
| **Arrival, Collision, and Timeout Rates** | All-flight arrival curve by elapsed time. Show counts and rates for static, moving and room contacts, including contacts within 2 s. Split by route difficulty and show time to termination by outcome. |
| **Goal Progress and Open-Space Loitering** | Closest and final distance to goal, distance gained on timeouts, path efficiency and low-speed time in open space. Separate unproductive stop–start motion from waiting for a blocked corridor. The current low-speed counter uses speed below 0.5 m/s and clearance of at least 1 m. |
| **Flight Jerk and Command Smoothness** | Per-flight RMS, 95th-percentile and peak translational jerk in m/s³, grouped by outcome and route type. Plot per-axis command changes, body-rate tracking error and rotor saturation on selected traces. Compare jerk on paired arrivals as well as across all outcomes. |
| **Obstacle Clearance and Near-Surface Exposure** | Lower-tail and minimum body-surface clearance, time and fraction of flight in clearance bands such as under 0.10, 0.30 and 0.65 m, and contact by surface. Include fast close passes and the existing 0.45 m band when comparing to older plots. |
| **Powered 180° Descents and Recovery** | Eligible routes, recovered powered arrivals per eligible route, near-180° duration, powered duration, peak descent speed, and clearance and altitude at recovery. Show paired 50 Hz traces of tilt, commanded and applied thrust, vertical speed and acceleration, jerk and distance to goal. |
| **Training Reward, Value Error, and PPO Updates** | Reward by channel alongside outcome rates, critic error, policy entropy, KL and clipping. Include actual transitions per density and original-goal arrivals per million transitions. |

Keep raw flight outcomes and sample counts. Inspect fixed paired traces for at least
a successful descent, an early collision, a low-progress timeout and a tight or
traffic-blocked pass. Missing telemetry in old checkpoints is missing data. Read
jerk and clearance jointly with outcome so stillness or short crashes cannot pass
as smooth, safe flight.

**Advance only on paired evidence.** Use the 5-percentage-point material success
gain and 3-point collision and timeout deterioration margins from the benchmark
as screening criteria. A motion improvement should reduce RMS jerk on matched
arrivals without a worse upper tail or meaningful deterioration in those outcomes.
For a speed claim, target a 15% paired arrival-time gain on qualified steep routes.
Support it with the all-flight arrival curve and repeatable 180° powered descents
with recovery. Treat seed 0 as screening evidence and keep the test split reserved
for the frozen setup. [Benchmark Evaluation and Statistics](https://github.com/Ritabrata-Chakraborty/MC-NAV/blob/main/docs/BENCHMARK_PLAN.md#7-evaluation-and-statistics)
