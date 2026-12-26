# Faster, more reliable flight in MC-NAV

Use `mc_sum` as the working baseline. The completed seed-0 ablations show that the worst
methods already see several times more completed episodes than the working methods because
they crash early. Prioritize a deadline-aware reward, better starting states, and a matched
test of advantage scaling. Extend one working run under the same curriculum to measure the
value of extra training. Reserve hindsight experience replay (HER) for a separate off-policy
pilot if reaching the **original** goals remains the bottleneck.

For agile flight, demonstrate a powered dive with recovery alongside banked descents and
low-thrust drops, then fine-tune on actual arrival and contact. Compare time and reliability
on paired development routes to see which maneuver belongs where.

This is a proposal based on source inspection, copied development results and the cited
papers. The numerical settings below are pilot choices. Their effects need to be measured
in Isaac. The benchmark continues to use the existing maps and thrust/body-rate interface.

## What the current results show

Seed 0, update 5,000, 160 development flights per arm. Flight time and path speed are
medians over arrivals only. Path speed is traveled distance divided by flight time, so
it also counts detours.

| Method | Arrived | Median time | Median path speed | Median peak speed |
| --- | ---: | ---: | ---: | ---: |
| `single` | 63/160 | 7.46 s | 3.48 m/s | 5.92 m/s |
| `mc_sum` | 101/160 | 7.84 s | 3.52 m/s | 5.56 m/s |
| `ensemble_mean` | 90/160 | 6.47 s | 4.00 m/s | 6.79 m/s |
| `mc_ensemble` | 85/160 | 7.66 s | 3.27 m/s | 5.19 m/s |
| `mc_wide` | 74/160 | 7.14 s | 3.38 m/s | 5.06 m/s |

Across these five arms, 144 arrivals finished at a goal at least 5 m below the start.
Only one reached more than 90° of tilt at any point. The per-flight summaries cannot
locate that tilt in the descent or establish that thrust accelerated the drone downward.
On `mixed_09_s1000`, route 2 at update 4,250, the goal was 16.27 m below the start.
All five saved flights arrived in 5.44–6.80 s without inverting. Speed varied within
those flights even after an 11-sample (0.22 s) moving average. The traces establish
speed variation. Diagnosing command jitter requires 50 Hz commands, body rates and
clearance, which the saved tracks lack. The chase GIF samples at 10 fps and smooths
its camera heading separately. The evaluation figures come from
`results/*_s0/eval/dev/iter_05000.json` and the paired `tracks/*.npz` files.
[Evaluator](../src/tests/evaluate.py#L116)
[Track and camera](../src/draw/chase_gif.py#L27)

### What the finished ablations change

These runs all spent 40.96 million transitions at 256 drones × 32 steps × 5,000 updates.
Training counts sum the logged completed episodes. The late development column averages
five checkpoints sampled every 250 updates from 4,000 through 5,000. They reuse the same
160 routes. The table is descriptive evidence from seed 0.

| Method | Training episodes | Training arrivals | Late dev success | Final dev outcome |
| --- | ---: | ---: | ---: | --- |
| `mc_sum` | 116,118 | 49,746 | 65.6% | 101/160 arrived |
| `ensemble_mean` | 149,830 | 63,123 | 56.0% | 90/160 arrived |
| `single` | 147,881 | 51,867 | 43.6% | 63/160 arrived |
| `single_wide` | 56,111 | 28 | 0% | 145/160 timed out |
| `mc_norm` | 651,136 | 149 | 0% | 160/160 collided |
| `mc_loss_sum` | 607,120 | 3 | 0% | 160/160 collided |
| `mc_pcgrad` | 560,917 | 2 | 0% | 160/160 collided |

The three normalized arms logged zero arrivals in every development evaluation.
`mc_norm` uses a single surrogate, which makes per-channel standardization the first
factor to isolate. Logs alone leave the causal mechanism open. In `single_wide`'s 145
final timeouts the median best progress was 0.37 m, measured as initial distance minus
the closest recorded distance. A short future goal could reward that tiny movement
without teaching recovery or a useful trip. The copied group 4 files reach only
development update 250 for `mc_gamma`, `mc_norm_gamma` and `mc_lagrange`. Use their
complete curves before drawing conclusions about discounting or the dual update.
[Run record](../HANDOFF.md) [Actor advantage reduction](../src/learn/ppo.py#L202)

The curriculum change deserves its own comparison. For `single`, success fell from
93/160 at update 3,750 to 63/160 at 5,000, with the densest three levels falling from
20/48 to 7/48. In the 250 updates on either side of the switch, the densest level's
share of collected transitions fell from 75.2% to 8.8%. `mc_sum` saw a similar exposure
change and finished with 25/48 on those three levels versus 24/48 at 3,750. This makes
a shared schedule effect plausible and calls for testing which learners are sensitive
to it. Use `steps_by_level` from `log.jsonl` for actual data exposure.
[Curriculum schedule](../config.py#L147) [Transition accounting](../src/learn/train.py#L121)

## Longer runs, longer flights and more useful episodes

| Decision | First comparison |
| --- | --- |
| More optimizer and simulator time | Branch `mc_sum` from the copied 5,000-update full-state checkpoint to 7,500, for 20.48 million additional transitions. Keep the original 3,750-update curriculum transition and uniform reset odds through the extension. Use the 4,000–5,000 and 6,500–7,500 development windows to judge gains. Extend `single` only if its late trend recovers or the schedule diagnostic identifies a reason to revisit it. |
| More useful episodes | Keep the transition budget fixed. Pilot a 25% reset mix of short, feasible training routes and reference-state starts, with 75% standard full starts. Draw these extra starts from training only. Report actual transitions and original-goal arrivals per million separately for full starts and curriculum starts, since short flights will increase episode counts by construction. |
| Longer episodes | Keep the task at 20 s. Revisit the cap only if new traces show repeated collision-free near misses late in the flight or teacher-verified routes that need more time. An airtime increase directly changes the objective and the reward bound. |
| Better credit assignment | Compare 64 steps per rollout at the same transition budget if failures concentrate around multi-second maneuvers. At 256 drones this uses 2,500 updates for the same 40.96 million transitions. Key the curriculum and evaluation to flown transitions so this comparison preserves their timing. |
| More evidence | Run the leading comparison on paired training seeds before expanding the method grid. Additional repetitions of the same checkpoint quantify simulator variation. Additional training seeds quantify whether the learning result repeats. |

Plain `--updates 7500` would move the curriculum transition to update 5,625 and the
trainer rejects a run directory with different settings. A continuation needs a new
output directory and an explicit final budget independent of the original curriculum
and checkpoint identity. Use full state and RNG for the continuation and verify that the
first resumed rollout matches within Isaac's repeat variability. If the 5,000-update
checkpoint can be restored but the budget split is unavailable, keep the matched
extension pending until the launcher can express it. Leave the stored baseline intact
as the shared prefix. [Resume and configuration checks](../src/learn/train.py#L49)

If additional uniform training yields little and dense-route performance still falls,
test a smooth change to all-density sampling against the existing abrupt switch on the
same prefix. For a future instrumented run, save full state before the switch and branch
both schedules at that point. One candidate blends toward uniform over the next
500 updates (4.096 million transitions). Log per-density exposure to distinguish this
intervention from simply training longer. A practical screening gain is about 5 points
in overall or prespecified dense-route success, with collision and timeout deterioration
inside the benchmark margins. An inconclusive seed-0 result warrants replication before
spending another 20.48 million transitions on the same branch.

## When hindsight replay earns a pilot

HER gives an off-policy learner credit for reaching a goal sampled from a later state
in an existing trajectory. It can help when flights cover useful space but rarely reach
their assigned destinations. The collapsed runs mostly provide short pre-impact traces.
An achieved waypoint on these traces gives little evidence about completing a standard
15 m-or-longer route. First quantify original-goal arrivals, distance gained and the
fraction of flights that reach useful intermediate states with enough clearance to
continue. A reset curriculum takes advantage of those states by putting the **current**
PPO actor there and collecting fresh rollouts. This is a tractable first comparison
with existing PPO. [Andrychowicz et al., *Hindsight Experience Replay*](https://proceedings.neurips.cc/paper_files/paper/2017/file/453fadbd8a1a3af50a9df4df899537b5-Paper.pdf)
[Peng et al., reference-state initialization in *DeepMimic*](https://arxiv.org/abs/1804.02717)

Keep vanilla HER out of the PPO optimizer. The stored action log probability was
generated using the original goal. Recomputing GAE for the new goal would make the ratio
and advantage refer to different tasks. Correcting the goal-conditioned state distribution
also takes more than re-evaluating per-step log probabilities. Hindsight policy gradients
uses explicit likelihood ratios across a trajectory or prefix and is a separate estimator.
For MC-NAV, changing the goal also
changes goal-aligned lidar rays and the proprioceptive frame. The executed collective
and body-rate action remains valid in physical units. [Rollout collection](../src/learn/ppo.py#L89)
[Goal frame and sensor history](../src/dnav/dnav_paper.py#L32)
[Rauber et al., *Hindsight Policy Gradients*](https://arxiv.org/abs/1711.06006)

**Trigger.** After the reward and reset comparison, evaluate on the original goal
distribution. Audit a fixed sample of training-map rollouts for meaningful contact-free
advances, such as reaching a clearance-qualified point 5 m along a feasible route, and
whether those flights subsequently arrive. Count collision, loitering and repeated
near misses separately. If useful prefixes are common and original-goal success still
plateaus, pilot goal-conditioned SAC with ordinary episode replay versus the same SAC
with future-goal relabeling. Match the real-transition budget, actor and critic sizes,
replay capacity, update-to-data ratio, original-goal resets, physical costs and random
seeds. First keep the winning reward including its potential in both arms. If the
question is whether HER can replace dense guidance, run a separate no-potential pair
using the same terminal, time and safety terms. Use the working PPO curve for context.
[Haarnoja et al., *Soft Actor-Critic*](https://proceedings.mlr.press/v80/haarnoja18b.html)

- Use the same goal-independent scan frame for both SAC arms, with a separate relative
  goal input and frame-consistent kinematics. Compare original-goal SAC with and without
  the observation change if attribution to the representation matters. Keeping exact
  goal-frame sensing instead requires rescanning saved poses and obstacle phases for
  each alternate goal; bin rotation cannot recover newly visible surfaces. Record the
  physical state, commanded action, scene phase, first contact and actual end reason.
  Store trajectories once and relabel when sampling. Measure memory and throughput on
  a small pilot before allocating a large lidar replay buffer.
- Sample only physically reachable and collision-free future positions within that
  trajectory. Keep original-goal experience in the batch and log relabel acceptance,
  distance and horizon. Recompute potential, arrival and first-entry masks with
  contact precedence. Treat an original arrival as a censored endpoint when the
  alternative goal is still active, using the saved post-step observation or dropping
  targets that lack a valid successor. Preserve the actual timeout, collision, action
  slew and obstacle motion. Keep real contact examples in training even when relabeling
  selected successes.
- Qualify the relabeling first on deterministic, clear training routes. With locally
  hidden traffic, sampling only futures in which a passage worked can underrepresent
  failed crossings. Report original-goal collision and success by encounter class, as
  well as wall time and interactions to reach the same performance. Approve a larger HER
  study only if it improves original-goal success or sample efficiency at matched safety.
  [Schramm et al., *USHER*](https://proceedings.mlr.press/v205/schramm23a.html)
  [Benchmark HER protocol](BENCHMARK_PLAN.md#6-her-decision)

## Reward and episode semantics

Make the task a race to the goal within 20 s. Arrival pays once and earlier arrival
retains more of the bonus. Use the following pilot against the current reward. Keep
the time, clearance and slew costs fixed in this first reward comparison.

| Event or cost | Channel | Current | Pilot |
| --- | --- | ---: | ---: |
| First entry into the goal region | Goal | +30 | +30 |
| Body contact with obstacle or room | Safety | −7 | −10 |
| Deadline expires without arrival or contact | Goal | 0, with value bootstrap | −8, terminal |
| Elapsed time | Goal | −0.15/s | −0.15/s |
| Low clearance | Safety | Up to −0.15/s | Up to −0.15/s |
| Command slew | Effort | Up to −0.05/s | Up to −0.05/s |

Give the learner remaining time in the observation. At the task deadline, set the next
potential and value bootstrap to zero and cut the advantage trace. Preserve the physical
next-state value across ordinary PPO rollout boundaries. The trainer currently gives
fresh drones a random episode age to stagger resets. For a true deadline, start with the
full time budget and let valid varied starts and episode lengths desynchronize the batch.
[Training initialization](../src/learn/train.py#L91) [GAE masks](../src/learn/ppo.py#L20)
[Pardo et al., *Time Limits in Reinforcement Learning*](https://proceedings.mlr.press/v80/pardo18a.html)

Verify the incentive to stay in the air before choosing weights. With `γ = 0.9988` and
running cost at most `0.007` per tick, the worst discounted cost of remaining airborne for
`n` ticks and then timing out is `0.007 (1−γⁿ)/(1−γ) + 8γⁿ⁻¹`. It peaks at 8.007 for
`1 ≤ n ≤ 1000`. An immediate collision costs at least 10. This comparison starts at
the same state and uses the same terminal-potential convention for both outcomes.
In an illustrative scalar calculation with only time costs, an attempt that arrives at
10 s with probability `p` and crashes at 5 s otherwise beats hovering to 20 s at roughly
`p > 16.7%` for the pilot versus `19.3%` for the current terminal payouts scored over a
finite 20 s episode. The current learner also bootstraps at that cap. These calculations
give a weight check and leave exploration as an independent problem. [Reward code](../src/env/acro.py#L58)
[Current reward design](REWARD_DESIGN.md)

Keep potential shaping as `γΦ(next) − Φ(current)`, with the goal critic’s `γ` used in
both places. This lets immediate progress help learning while making approach–retreat
cycles cancel in the full discounted objective. Keep Euclidean potential in the first
pilot. If flights repeatedly stall behind blocks, compare a capped static-geodesic
potential in a separate arm and check detours that initially increase Euclidean distance.
Use one-time ordered gate credit only in a dedicated racing task with actual gates.
Avoid recurring bonuses for speed, downward velocity, throttle, tilt or spins. Each
can pay during a flight that makes no reliable progress toward arrival.
[Ng, Harada and Russell, *Policy Invariance Under Reward Transformations*](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)
[Song et al., *Reaching the Limit in Autonomous Racing*](https://arxiv.org/html/2310.10943)

Use the same event detector in training and evaluation. Today arrival is checked at the
end of a 20 ms control step, and contact is sampled at the end and at an interpolated
midpoint. Fast, glancing sphere crossings and thin contacts can fall between samples.
Check swept goal entry and contact against actual 5 ms physics states and moving-block
poses, with finer checking around near misses. Preserve contact precedence within the
control step for the first pilot. Probe grazing the room and moving blocks, simultaneous
goal and contact, fast goal crossings, timeout versus arrival at the deadline, and a
pause while traffic makes a corridor unavailable. Score a short post-arrival continuation
as a diagnostic on steep descents so an inevitable floor strike is visible. First entry
remains the benchmark’s terminal event. [Event detection](../src/env/nav_env.py#L90)
[Physics stepping](../src/env/isaac_drones.py#L104)

The scalar bound depends on the relative values of the channels. `norm="channel"`
rescales each channel's advantage before weighting. A small slew term can then exert
influence comparable to the collision term. Discounting safety over a shorter horizon
also changes the objective. Start with `single` and use `mc_sum` to check that the policy
still learns when the same raw weighted advantage is decomposed. For a gradient-combination
pilot, first compare `loss_sum` and PCGrad on matched raw-unit actor advantages, with one
shared scale and the same discount. For example, divide each weighted advantage by the
standard deviation of their weighted sum. Keep `mc_sum` as a reference because clipping
each channel's PPO surrogate separately differs from clipping their sum. Critic target
normalization can stay. On identical rollouts, record raw and scaled advantages on
early-crash, timeout and approach samples,
plus alignment between the combined actor update and the collision-cost gradient. If
a fast policy still trades too many arrivals for contacts, pilot a separate collision
constraint using a binary contact cost, its own critic and a dual update against the
episode collision rate. Track the rate by route class and check feasibility with the
teacher before setting the budget. The existing `mc_lagrange` weights a normalized safety
channel that also contains proximity costs. [Actor reduction and dual update](../src/learn/ppo.py#L208)
[Achiam et al., *Constrained Policy Optimization*](https://proceedings.mlr.press/v70/achiam17a.html)

## Teach the powered descent with feasible demonstrations

For a fixed-pitch quadrotor gravity is always downward. What changes is the thrust
direction. The simulator applies thrust along body +z. With body +z pointing down,
full collective adds to gravity. The constants imply about 4.4 g downward when fully
inverted and all rotors are at maximum, before rotor lag and attitude corrections.
At the 10 rad/s roll and pitch limits a 180° turn about one axis takes at least 0.31 s
at the commanded rate, even before spin-up and braking. The mixer trades collective for
turning authority at saturation. Short drops may favor cutting thrust and staying
upright. Large drops with clear space may favor the flip. The switch to recovery depends
on downward speed, the space to rotate and brake, and whether traffic can enter the
corridor. A 10 m lidar range makes it important to measure that reserve. At 15 m/s,
even an ideal upright stop at full thrust takes about 4.7 m, before any rotation or
motor response. [Motor model and mixer](../src/env/hummingbird.py#L13)
[Foehn, Romero and Scaramuzza, *Time-Optimal Planning for Quadrotor Waypoint Flight*](https://arxiv.org/pdf/2108.04537)

**Use splines to propose routes and initialize the expert.** A spatial spline gives
positions. A timed spline adds derivatives and a target thrust direction proportional
to desired acceleration minus gravity. Ordinary mild descent splines therefore keep the
vehicle upright. A powered dive needs downward acceleration greater than gravity while
inverted. The inferred thrust direction is ill-conditioned near zero thrust during the
transition. For these maneuvers, solve or track in full state, with explicit attitude,
body rates and actuator limits. Run three teachers on paired clear descents first:
upright low-thrust, banked and powered inverted. Measure first-entry time, contact and
recovery margin. Only use powered-inverted demonstrations as the preferred answer in
states where the replayed maneuver earns that preference. [Mellinger and Kumar, *Minimum Snap Trajectory Generation and Control for Quadrotors*](https://ieeexplore.ieee.org/document/5980409)
[Kaufmann et al., *Deep Drone Acrobatics*, §§ III.A–C](https://arxiv.org/pdf/2006.05768)

1. **Generate on training maps.** Use existing geometry for clear descents of varied
   height and lateral offset, open straight runs, banked turns, braking and recovery,
   static detours, and routes that require yielding to moving blocks. Use a time-scaled
   spline or waypoint corridor to seed a constrained trajectory optimizer. Track and
   replan with a teacher that sees the simulator state and obstacle geometry. Replay
   in the benchmark dynamics with the same thrust limits, mixer, rotor lag and collision
   checks. Keep recovery states as well as nominal runs. Record rejected cases and
   their reasons so the dataset's limitations are visible.
2. **Collect observations and actions through the simulator.** Save the student’s
   lidar history and proprioception at every 50 Hz step, along with the teacher’s
   normalized collective and rate command before mixing. Save map and route IDs,
   obstacle phase, pose, velocity, rotor state, previous command and feasibility for
   replay. Balance by maneuver and stage so long steady segments cannot dominate the
   flip and recovery. Keep the actor free of privileged path and obstacle fields. In
   ambiguous left/right situations, use a consistent decision based on visible cues
   where possible and measure disagreement. If longer scene history or a route cue
   is needed, test it as a separate observation change shared by all methods.
3. **Warm-start the same PPO actor.** Fit the Beta mean to expert commands in normalized
   action units with a robust regression loss. Check the fitted distribution's variance
   independently so PPO starts with enough exploration to recover. Score the cloned
   policy in closed loop before fine-tuning. Run rollout/relabel rounds with a replanning
   teacher if the clone drifts or stalls off the demonstrated paths. Include states with
   residual angular rates, off-center velocity, bad approach angles and traffic changes.
   Let PPO fine-tuning optimize arrival and contact directly. Use a temporary imitation
   loss only if fine-tuning erases validated skills, and taper it as performance recovers.

Loquercio et al. use a privileged expert and spline candidates for fast cluttered flight.
Their student predicts local trajectories. Kaufmann et al. provide the closer precedent
for direct thrust and rate imitation, with a maneuver reference available to the student.
MC-NAV’s actor has a goal and local sensing, so the demonstration study has to show that
it can recognize when each action is appropriate. DAgger addresses recovery from states
the learner actually visits. Racing experiments also support removing trajectory tracking
as the final objective so the policy can choose a safer line in changing conditions.
[Loquercio et al., *Learning High-Speed Flight in the Wild*](https://rpg.ifi.uzh.ch/AgileAutonomy.html)
[Expert trajectory representation](https://rpg.ifi.uzh.ch/docs/PhD21_Loquercio.pdf#page=213)
[Kaufmann et al., *Deep Drone Acrobatics*](https://arxiv.org/pdf/2006.05768)
[Ross, Gordon and Bagnell, *DAgger*](https://proceedings.mlr.press/v15/ross11a.html)
[Song et al., *Reaching the Limit in Autonomous Racing*](https://arxiv.org/html/2310.10943)

## Curriculum, PPO and jitter

- Start with easy arrivals and reference-state resets interleaved with normal starts.
  Short training-only routes teach contact-free arrivals. Mid-maneuver states expose
  the learner to the payoff and recovery before it can execute the whole maneuver.
  A valid reference reset restores pose, velocity, angular rates, rotor state, previous
  command, obstacle phase and lidar history. Preserve a share of full starts throughout.
  Once arrivals and recoveries are reliable, shift toward the standard routes and more
  traffic. Keep 20–30% rehearsal of earlier training cases as a starting point. Replay
  the same curriculum schedule across arms and record actual transitions per route class.
  Swift used starts at varied gates with bounded state perturbations on its known course.
  [Kaufmann et al., *Champion-Level Drone Racing*](https://www.nature.com/articles/s41586-023-06419-4)
- First compare learning rate `5e-4` to `2e-4` at the same batch and four epochs. Over
  updates 4,760–5,000, the median logged KL was 0.029 for `single` and 0.038 for `mc_sum`,
  with clip fractions of 0.484 and 0.453. Use KL/clip fraction and development performance
  to decide whether to try `1e-4`, fewer epochs or a KL stop. If using a KL stop, compute
  a rollout-level estimate between epochs and pilot `0.01–0.02` as a target band. Keep
  512-sample minibatches as a separate comparison and preserve fixed minibatch shapes
  for CUDA graphs. [Current PPO settings](../config.py#L57)
  [Schulman et al., *Proximal Policy Optimization*](https://arxiv.org/abs/1707.06347)
- The 32-step rollout covers 0.64 s. With `γ = 0.9988`, `λ = 0.98`, the geometric GAE
  trace scale is about 0.94 s before rollout truncation. This puts substantial weight on
  the critic’s estimate before a multi-second dive or detour has finished. Compare 64
  steps first, then `λ = 0.99` if longer-horizon credit assignment still looks weak. Keep
  discount, shaping and transition budget matched. Report optimizer steps per million
  transitions and memory use. Sparse terminal rewards still benefit from good starts
  and a competent teacher.
- Compare greedy commands, sampled commands and measured rates on matched flights.
  The initialized Beta is approximately `Beta(1.69, 1.69)` per action. Its single-axis
  standard deviation corresponds to about 4.8 rad/s in roll and pitch, sampled at 50 Hz.
  Random exploration can make sustained rotations rare. The evaluator already uses the
  Beta mean, so inference jitter can also come from the mean policy, discontinuous
  top-three lidar bin selection or rate tracking under saturation. Check which changes
  coincide with command sign reversals. For a noisy mean policy, pilot a light temporal
  consistency loss on neighboring policy means, excluding reset boundaries. Measure
  the preserved response to a real obstacle and a deliberate brake or reversal before
  increasing regularization. If only sampled actions oscillate, tune exploration after
  the warm start. Changing sampling or holding actions across steps changes PPO’s
  behavior distribution and requires corresponding action log probabilities.
  [Beta actor](../src/learn/ppo.py#L182) [Lidar bin selection](../src/dnav/dnav_paper.py#L71)
  [Mysore et al., *Regularizing Action Policies for Smooth Control*](https://arxiv.org/abs/2012.06644)

## Pilot order and decision criteria

1. **Qualify the metrics.** In lab Docker, replay hover, deliberate early crash,
   approach–retreat, fast arrival, tight detour, traffic yield, powered dive and
   recovery. Check the terminal masks and returns. Re-fly baseline checkpoints on
   fixed route IDs, obstacle phases and repeated evaluations with the same event
   detector to estimate Isaac repeat variability. Compare the three finished normalized
   arms with `mc_sum` on the same rollout data with original and shared scaling before
   assigning the failures to gradient surgery. Use early and late checkpoints so a
   probe of a fully collapsed policy cannot stand in for the lead-up to collapse.
2. **Test the navigation changes and the budget separately.** Run the deadline and
   reward preset against stock `mc_sum` with the same optimizer and full-start route
   sampler. If that package helps, isolate the terminal payouts using the same clock
   observation and masks, with −7 contact and zero timeout payout as the control. Then
   compare with and without the easier reset mix. In a separate fresh result directory,
   the unmodified-reward `mc_sum` continuation tests the budget. Use 500–1,000 updates
   for early screening and take contenders through the all-density phase before selecting
   a shared setup. Spot-check the winner on `single` before generalizing. Record the
   reward, observations, event detector, curriculum and budget for each branch.
3. **Measure what imitation adds once the teacher passes the descent comparison.**
   Compare scratch PPO, cloned actor before PPO, and
   cloned actor fine-tuned with PPO. Give scratch and warm-start PPO the same reset mix
   and on-policy budget. Report demonstration generation, imitation compute and any
   teacher-assisted reset data separately. Include a cheap ablation with upright/banked
   demonstrations only to determine whether inverted examples teach a distinct skill.
   Use three paired pilot seeds if the initial runs justify it. Select the reset and
   reward settings before invoking the HER trigger, since each addresses a different
   bottleneck. Freeze the winning shared setup before returning to the critic and
   gradient-combination comparison.

Measure success by deadline, collision by surface, timeout and the fraction that arrived
by each elapsed time. A cumulative arrival curve uses every flight as the denominator,
so selecting only the quickest successful routes cannot improve the headline. Report
paired arrival time separately on routes both policies finish, with the count and route
classes. Include open flight, steep descent with verified recovery space, tight detours
and traffic. For each, record progress speed, stop–start cycles in open space, time spent
yielding, 50 Hz mean/applied command variation, rate error, rotor saturation and minimum
clearance. Use paired trace panels of goal distance, speed, clearance, attitude and
commands to locate each slowdown. For powered descents record the overlap of inversion,
downward thrust and increasing downward speed, along with altitude and clearance at recovery. A maximum
tilt alone can include a loss of control. [Benchmark evaluation and statistics](BENCHMARK_PLAN.md#7-evaluation-and-statistics)

Use the benchmark's proposed 5-point material success margin and 3-point collision and
timeout deterioration margins for review. For a speed claim, start with a 15% reduction
in paired arrival time on clear feasible descents, supported by the all-flight arrival
curve, the safety margins and repeatable powered descents where the teacher shows an
advantage. Faster open flight and appropriate yielding in traffic can both be wins.
Keep test maps closed until the shared task, learner and analysis are frozen.
