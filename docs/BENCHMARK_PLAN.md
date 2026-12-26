# MC-NAV benchmark protocol

**Status.** Research design for review. Numerical pilot targets below are proposed.
Freeze the final protocol and manifests before confirmation. The one task is `acro`:
thrust and body-rate commands (user's decision, 2026-12-23). The velocity-controlled task
is dropped. D-NAV supplies the starting point for the observation encoder.

## 1. Research question and evidence

For a single UAV commanded through collective thrust and body rates, which modifications
to PPO improve goal reaching and collision outcomes, and how do their effects change
with route geometry and moving-obstacle encounters? The benchmark compares three
mechanisms: reward-decomposed value estimation, averaging redundant value estimates,
and projecting conflicting actor gradients. Report the trade-offs and the uncertainty
in each contrast.

The previous plan had the right ingredients but left four identification problems.

- Preset density alone cannot explain a method difference. The existing mixed rooms
  provide the common benchmark. Use matched flight and learning diagnostics to
  identify which route or encounter features warrant a controlled test.
- Most comparisons mixed changes in critic capacity, advantage scaling or PPO
  clipping. In particular, clipping a joint advantage and summing separately clipped
  objectives differ once clipping activates.
- The proposed methods lacked the MC-plus-ensemble cell. The current learner
  explicitly rejects that combination, and its scalar `ensemble_min` takes the
  minimum **advantage**. This operation differs from TD3's target-Q minimum and
  establishes no guarantee about flight safety. [Learner](../src/learn/ppo.py) ·
  [TD3](https://arxiv.org/abs/1802.09477)
- The toy smoke test establishes basic learner operation. The handoff records
  the pilots of the body-rate task, which still needs its
  development runs. [Handoff](../HANDOFF.md)

The contribution is a controlled, reusable UAV benchmark and estimates of
method-by-condition effects. Value decomposition predates this study. GCR-PPO
already studies reward-wise advantages and priority-based gradient projection in
robot PPO. LoNG uses critic-specific horizons, and the prior local audit identifies
composite twins and horizon selection in Chen et al.'s MDTD3. The earlier internal
2-D TD3 study found a short-safety recipe promising on its primary maps but observed
large timeout rates on an unseen gap-wall family. Include timeouts alongside collisions
when interpreting UAV results. [Reward decomposition](https://arxiv.org/abs/1706.04208) ·
[GCR-PPO](https://arxiv.org/html/2509.14816v1) ·
[LoNG](https://arxiv.org/abs/2612.15247) ·
[Chen et al.](https://doi.org/10.1109/TETC.2025.3644748) ·
[Internal 2-D results](../external/mcrl/final_study/2026-10-29_v1/RESULTS.md)

## 2. D-NAV reference and agile benchmark task

**D-NAV reference.** The velocity-controlled D-NAV runs are no longer part of the benchmark. The
arm `dnav` keeps D-NAV's shared actor-critic encoder on the body-rate task. The port of the
released checkpoint ([evaluation](../src/tests/eval_dnav.py)) stays as a check of the simulator and
rotor model only.

**Controlled track.** Train all comparison actors from scratch in the mixed rooms
with the Hummingbird dynamics. The policy issues collective thrust and three body rates
at 50 Hz, tracked by a rate controller and rotor mixer at 200 Hz. The neutral action hovers.
Limits are 10 rad/s in roll and pitch and 3 rad/s in yaw, with no limit on tilt, so flips are
possible. The cap is 1,000 steps (20 s). Freeze it after checking arrival times for
qualified routes. This replaces the attitude-angle interface proposed in an earlier draft,
whose tilt targets would rule out flips.

Reuse D-NAV's top-3, three-frame lidar encoder design and provide goal-relative
kinematics, measured attitude, body rates and the previous command to each policy.
Freeze the observation frames, scaling, lidar history, actuator model, controller gains,
limits, architecture and training schedule across methods. Independent critic encoders
receive the same inputs and preprocessing. Use scalar PPO (`single`) with this interface
as the baseline for the agile critic comparisons. [Commands](../src/env/acro.py) ·
[Controller](../src/env/hummingbird.py) · [Settings](../config.py)

**Reward.** Use a goal channel with first-arrival reward and distance shaping, a
safety channel with contact and body-clearance costs, and an effort channel with a
small slew cost on the applied thrust and body-rate commands. Freeze all three raw channels
and their weights across arms. Sum them for scalar PPO and verify the scalar target
on identical transitions with matched value estimates. Calibrate the reward in the
body-rate scalar pilot before comparing critics. [Reward design](REWARD_DESIGN.md)

**Events and resets.** End at first reach within 0.5 m, geometric collision, arena exit or
the cap. Evaluate the final physics transition and resolve ties in the order collision,
exit, arrival, cap. Compute collision and signed clearance using an attitude-dependent
UAV body proxy and static or time-interpolated moving obstacle geometry. Qualify
the check at physics substeps against analytic and physics fixtures for high-speed
passage and rotation. Classify the first contact as static, moving or room boundary. Keep
lidar-threshold events as a reference diagnostic and measure their disagreement with
geometry. Reset body, controller and observation history together. Treat the cap as a
rollout truncation of the training goal-reaching task and bootstrap from the pre-reset
observation while cutting the GAE trace at every reset. The benchmark scores failure
to arrive by the frozen evaluation cap as a timeout. If a later variant makes a deadline part of the training
objective, expose remaining time and use a terminal mask there. [Time limits in RL](https://proceedings.mlr.press/v80/pardo18a.html)

## 3. Base maps and scenario manifests

Use the existing mixed 3-D room family as the benchmark environment for every core arm.
The ten presets, `mixed_09` through `mixed_36`, are closed 40 × 40 × 40 m rooms
with static, moving, resizing and moving-and-resizing blocks. Preset density ranges
from 0.9% to 3.6%, counting resizing blocks at maximum size. The generator provides
50 connected free points per room by default. Use the existing 15 m minimum
start–goal separation. The saved rooms are the initial assets and integration
fixtures. Generate fresh layout seeds from the same presets for independent
development and test banks. [Map format and guarantees](../src/maps/README.md) ·
[Presets](../config.py) · [Saved maps](../maps)

- Keep each track's policy, observation and control interfaces fixed. Feed the room's static
  and time-varying boxes and six boundaries into the simulator, lidar and collision
  scorer from the same episode clock. Verify wall and ceiling sensing, resizing
  geometry and reset behavior before training. Use the room's vertical extent in
  place of the native D-NAV altitude limit. Validate feasible flown routes with the
  rate controller, including banked turns, altitude changes, and recovery within
  the chosen cap and sensor coverage.
- Split by layout seed before generating routes or motion phases. Balance the
  same preset mix across arms, record achieved density and choose the final layout
  and route counts using development precision. Pair exact room, start, goal,
  obstacle phase and sensor settings across methods. Reuse the scenario manifest at
  every scheduled evaluation. Index motion by episode time and verify that resets
  in other environments cannot change a scenario's trace.
- Record route distance and altitude change, static geodesic length, bottleneck
  clearance in three dimensions, available bypasses and the moving or expanding
  blocks near the nominal route. Compute these descriptors from the scenario and
  a common reference route where possible. Record realized clearance, encounters,
  near-wall travel and avoidance maneuvers separately. A realized encounter can
  depend on the policy trajectory.
- Keep the mixed-room layout, obstacle types and presets as the primary benchmark.
  Native D-NAV scenes remain the reproduction reference. Use additional maps only
  for a focused follow-up motivated by evidence from the mixed rooms, as specified
  in §5.

## 4. Comparison arms and ablations

Use equal reward weights and a common discount before testing weighting and horizons.
Keep independent critic initializations, per-critic target normalization and the value-loss
recipe explicit. Aggregate in original reward units after undoing value normalization.
Use the same rollout, minibatch, optimizer and update schedule in the budget-matched
comparison.

| Arm | Critics | Actor update |
| --- | --- | --- |
| S (`single`) | One scalar value | Standard PPO on the scalar advantage |
| E (`ensemble_mean`) | Three independent scalar values | Mean member advantage, then the S rule |
| MC (`mc_sum`) | One value per reward channel | Sum channel advantages, then the S rule |
| MC+E (new) | Three independent values per channel | Mean within channel, sum channels, then the S rule |
| Wider S (recalibrate `single_wide`) | One scalar value matched to the E and MC critic parameter budget | S rule |
| Wider MC (new) | One wider value per channel, matched to MC+E's critic parameter budget | MC rule |
| MC with summed losses (`mc_loss_sum`) | Same as MC | One clipped objective per channel, with per-channel standardized advantages, then sum the gradients |
| MC with PCGrad (`mc_pcgrad`) | Same as summed-loss control | Same losses and scale, PCGrad in place of summation |

Specify the ensemble target and reduction axis. For the primary mean ensemble, each
member computes its own GAE and return target from the same rollout. Each trains on
its own target. Average its raw advantages before shared actor normalization. The
default diversity source is independent initialization. Measure error correlation before
adding bootstrap masks. Use the same output scale, entropy treatment, actor clipping
and optimizer for PCGrad and its summed-loss control. Seed projection order independently
of rollout sampling. Keep actor parameters and actor initialization identical within
each seed block.

**Critical contrasts.**

- **Decomposition.** MC vs S, then MC vs wider S and E. The last comparison holds the
  number of independent critics fixed. With common discounts and boundary masks,
  raw GAE is linear. On the same trajectory the scalar and summed channel advantages
  agree if the scalar prediction equals the sum of channel predictions at every value
  evaluation. An empirical gap can come from function learning, target scaling or
  capacity. Generic critic width 234 was chosen for a flat encoder. Recompute parameter
  counts using the actual D-NAV encoder and report critic update time and memory.
  If decomposition appears favorable, use a fixed-policy critic-fit probe to check
  whether the summed predictions improve in raw units under the same return definition.
  A matched-width multi-head critic with a shared encoder can then test whether
  decomposition needs independent encoders. Account for target scaling in that probe.
- **Ensembling.** E vs S and wider S, MC+E vs MC and wider MC. Report the interaction
  `(MC+E − MC) − (E − S)` for the fixed-width factorial, alongside the wider controls.
  These comparisons separate extra independent predictions from simple widening as
  far as the chosen controls permit. Measure whether averaging lowers held-out value
  error or advantage variance. Shared rollout targets can make errors highly correlated.
- **Gradient projection.** Compare PCGrad with summed per-channel losses. Freeze the
  channel normalization, entropy bonus, clip settings and aggregation scale across the
  pair. Quantify how often it changes direction and step norm. On identical frozen
  batches also compare the summed update after norm matching to the projected update.
  If magnitudes differ materially, run a prespecified norm-matched training sensitivity
  before attributing performance to the projection direction.

**Secondary ablations, in order.**

1. **Advantage scaling and clipping.** Add `mc_norm` for same-clipping MC vs MC with
   per-channel normalization. On the same standardized advantages compare joint and
   per-channel clipping with fixed matching scale, accounting for final joint
   standardization. A same-batch gradient test at ratio 1 and inside/outside the clipping
   interval should precede training. For reward-weight sensitivity, multiply after
   channel normalization or use fixed reference scales. The current learner weights
   rewards before standardizing the channels, which can cancel positive scale changes.
   Verify the effective actor weights explicitly.
2. **Safety horizon.** Compare equal-discount MC to MC with only safety gamma shortened,
   and include scalar PPO with all discounts shortened as a control for generic
   short-horizon effects. Repeat horizon contrasts with a fixed `lambda`. At 50 Hz,
   gamma .99 and .95 have discount time constants of about 2.0 and 0.39 seconds.
   Choose or convert discounts in seconds when comparing across control rates.
   These are distinct from the GAE trace and rollout length. Treat channel-specific
   discounting as a change to the learning objective. Freeze choices from controller
   response times and development encounter lengths. Keep a long-warning case where
   early avoidance matters.
3. **Reward sensitivity.** Compare safety weights 0.5, 1 and 2 as a development
   starting grid for scalar PPO and the main contrasts. Report success–collision
   trade-offs at common weights, with any tuned operating points reported separately.
   Test dense progress vs a sparse arrival-only goal channel on a bounded PPO subset.
4. **Ensemble reductions and combinations.** Consider a two-member control, independently
   resampled critic fits, and minimum-advantage reduction separately. Mean and minimum
   need identical member capacity and inputs. An exploratory MC+E+PCGrad arm requires a
   summed-per-channel-loss MC+E control. PCGrad then sees per-channel objectives, with
   averaging confined to critics estimating the same channel.
5. **Other optimizers and constraints.** Use CAGrad as a literature comparator if the
   gradient family is expanded. Use the same sum control, budget and objective list.
   Keep MGDA, UPGrad and ConFIG exploratory. Treat a learned collision penalty as a
   separate constrained-learning study that specifies cost, horizon and multiplier
   updates, rather than interpreting the existing moving penalty as a safety guarantee.

## 5. Diagnose differences before designing follow-up maps

Start with the performance contrasts between matched arms on the base rooms. Use
the development runs and the monitoring in §8 to identify where outcomes diverge.
Keep the base benchmark's locked evaluation bank independent of this search.

1. **Select cases from paired outcomes.** Compare methods at the same training
   budget on identical room, route and phase IDs. For a contrast with a meaningful
   gap, inspect cases that favor the method, cases where the methods tie, and cases
   that favor the control when available. Record the selection rule and the counts
   in each category. Include several seed blocks, earlier scheduled checkpoints
   and representative successes and failures. Publish representative traces and
   retain the full paired outcome table so a favorable case cannot stand in for
   its frequency.
2. **Trace behavior and learning signals.** Replay selected checkpoint pairs.
   Align trajectories at comparable events such as approach to a passage, closest
   encounter, yielding, traversal and recovery. Use unsmoothed windows around
   those events alongside the training trends. Record pose, realized velocity and
   body rates, thrust and body-rate commands, rotor saturation, geometry and clearance,
   reward components, value targets and errors,
   advantages, PPO actor and critic losses, KL and clipping. Inspect per-channel
   actor gradient norms and cosines, projection frequency and direction change for
   PCGrad against its summed-loss control. For MC, examine whether the component
   value estimates improve the summed prediction in raw units. For MC+E, also look
   at member spread, residual correlation and whether averaging reduces error.
   Compute PPO ratios with the behavior log probabilities belonging to each rollout.
   For a common-data PCGrad check, compute sum and projection on the same objective
   gradients from a frozen on-policy batch. For critic comparisons on common data,
   use a fixed reference policy and a shared return definition. A gradient pattern
   or loss difference is evidence for a candidate explanation and can also reflect
   changes in state visitation and PPO scaling.
3. **Check the candidate situation across the base suite.** State a measurable
   descriptor and a directional method-by-condition hypothesis. Check the paired
   contrast across development layouts and training seeds beyond the selected
   cases. Prefer a descriptor fixed by the scenario, such as body-inflated route
   clearance, for the interaction analysis. Use realized trajectory features to
   interpret behavior. Document competing explanations, including a route shortcut,
   goal distance, a vertical escape or timeouts. Treat the discovery result as
   exploratory and use independent layouts and seeds for confirmation.
4. **Build a focused test when warranted.** For example, if the base maps show a
   repeatable PCGrad or MC advantage at low clearance, create a matched wide-to-thin
   passage series on fresh layouts, or raise density if occupancy is the factor
   implicated by the evidence. Keep route length, altitude change, sensor settings,
   and motion as comparable as possible. Check 3-D bypasses, verify a safe flown
   route at each width, and include the original clearance as a control. Define
   the range, contrast, outcome margins and analysis before scoring new maps. Use
   frozen base-trained policies first to test transfer. Any retraining on the
   altered rooms answers a separate question and uses matched budgets for every
   selected arm. Report the result as a focused follow-up to the base benchmark.

A credible follow-up should show that the method's advantage changes with the
manipulated feature, with success, collision and timeout reported together. Base
maps remain sufficient for reporting the overall comparisons if no candidate
situation repeats. [PCGrad](https://arxiv.org/abs/2001.06782) ·
[GCR-PPO](https://arxiv.org/html/2509.14816v1)

## 6. HER decision

**Keep ordinary hindsight experience replay out of the main PPO benchmark.** HER was
designed for off-policy replay. Changing the goal changes the distribution that generated
the action. Reusing PPO's rollout log probability with a relabeled goal does not
produce an on-policy sample for that goal. Goal relabeling also requires rebuilding
goal-aligned lidar history and kinematic features. For thrust and body rates,
preserve the executed command and original yaw reference when reconstructing the
transition. [HER](https://arxiv.org/abs/1707.01495) ·
[Hindsight Policy Gradients](https://arxiv.org/abs/1711.06006) ·
[D-NAV port](../src/dnav/dnav_paper.py)

If sparse PPO struggles, that is a result about exploration under that reward. First
measure dense vs sparse PPO with identical resets and maps. If hindsight is worth a
second paper question, use a **separate** goal-conditioned off-policy study with one
fixed algorithm, scalar vs MC crossed with replay vs HER, and a matched dense baseline.
Match real transitions, minibatch sizes and updates per real step. Use a fixed
body/world-frame action convention for relabeling, or reconstruct the executed command
and its representation under the new frame with induced action support checked.
Rebuild goal-dependent features and history from logged raw poses and rays. Preserve
the exogenous obstacle trajectory and observed collision/effort events. Recompute
goal rewards and stop the relabeled episode at its first valid success or physical
termination. Handle original-success cutoffs as censored trajectories if the new goal
has not been reached. Goal-free immediate costs still have goal-conditioned returns
under a goal-conditioned policy. Test a static subset first and quantify future-goal
sampling bias when moving obstacles are stochastic or partially observed.
[USHER](https://proceedings.mlr.press/v205/schramm23a.html)

## 7. Evaluation and statistics

- **Outcomes.** Report success as primary, with collision and timeout as required
  companions and out-of-bounds separately. Show static vs dynamic contact, minimum
  clearance and near misses among all episodes with a frozen clearance threshold
  and duration rule. For efficiency report capped time to successful arrival, path
  length and static-geodesic SPL with failures scoring zero. On moving maps, the
  static geodesic is a geometry-only reference. Report success-only time and path
  length with denominators. Report applied-command slew, rotor saturation and
  body-rate tracking during agile maneuvers. Measure physical energy independently
  if the simulator exposes a validated power estimate.
- **Learning and cost.** Report final fixed-budget performance, learning-curve area on
  an identical schedule and time to a predeclared development success threshold
  with unreached runs censored. Count real UAV control transitions, PPO updates,
  distinct maps and concurrent environments. Include wall time, simulator vs update
  time, inference latency, peak GPU memory and critic parameters. Compare at fixed
  transitions first and show fixed wall-time snapshots as a cost sensitivity.
- **Independent units.** Train independent seeds. Pair matching seed blocks across
  arms for initialization and scenario schedules, while isolating RNG streams by
  purpose. Pair all evaluation maps and traces. Resample whole seed blocks and
  base-layout blocks in a crossed paired bootstrap for uncertainty over both
  populations. Keep routes and motion phases together inside each map block.
  In a focused test, keep matched map variants in the same block.
  Report per-seed and per-map results as well as condition means and intervals.
  With few seeds, verify interval behavior in development with a prespecified
  seed-level sensitivity analysis. Hundreds of episodes from one policy or shared
  world are not hundreds of training replications.
- **Confirmatory family.** Predeclare four two-sided success contrasts across the
  base rooms with equal preset weights. Use MC − S, MC+E − MC, the factorial ensemble
  interaction, and MC with PCGrad minus MC with summed losses. Use simultaneous
  intervals or Bonferroni over the four and show collision and timeout on the same
  contrasts. Report preset-level estimates and capacity controls. Treat
  encounter-specific findings on the development suite as exploratory. For a
  focused test, estimate the method-by-feature interaction on independent maps and
  seed blocks. Report its interval alongside the effect in each condition.
- **Practical meaning.** Proposed decision margins are 5 percentage points for a
  material success difference or interaction, and 3 points for collision or timeout
  deterioration. Justify and freeze margins before confirmation. A method gets a
  favorable headline only when the success gain is material and prespecified bounds
  exclude meaningful collision and timeout deterioration, or in a separately labeled
  collision-improvement claim when success and timeout remain within their allowed
  margins. Otherwise report the trade-off or uncertainty. Formal safety-related
  claims need prespecified joint bounds. For example, classify a success improvement
  only if its adjusted lower bound exceeds zero, its point estimate reaches 5 points,
  and the joint upper bounds for collision and timeout deterioration are each below
  3 points. For a collision improvement, require a collision reduction with a point
  estimate of at least 3 points, an adjusted interval excluding zero, and joint bounds
  ruling out success loss and timeout increase of 3 points or more. If several
  configurations are closely matched, report the intervals and trade-offs.
- **Selection and attrition.** Use a fixed final checkpoint for primary results.
  Use only development layouts and seeds to choose training length, tune parameters
  or set margins. Spend an equal configuration budget per compared family if
  reporting tuned results. Freeze fixed defaults for the primary mechanism comparison.
  Define infrastructure retry and numerical failure rules in advance. Retain failed
  attempts, report missing runs and never add seeds based on test outcomes.
  [Deep RL That Matters](https://arxiv.org/abs/1709.06560) ·
  [Statistical Precipice](https://arxiv.org/abs/2108.13264) ·
  [Procgen](https://arxiv.org/abs/1912.01588)

## 8. Training monitoring and evaluation cadence

A PPO update means one rollout followed by its configured optimization epochs.
Use cumulative UAV control transitions as the common x-axis. At the prototype batch
size of 256 drones and 32 control steps per rollout, 50 updates are 409,600 transitions
and 500 updates are 4,096,000 transitions. Recompute these counts for the frozen agile
configuration. The windows below are proposed defaults to freeze after the development pilot.

| Monitor | Values to log | Cadence and summary |
| --- | --- | --- |
| Step reward | Raw goal, safety and effort reward, weighted total, and the individual arrival, proximity and smoothness terms | Each rollout. Keep a transition-weighted mean over the latest 50 updates, with a 500-update trend. |
| Agile control | Applied thrust and body-rate commands, rate tracking error, tilt and rotor saturation fraction | Each rollout. Show the latest 50 updates and inspect raw traces for paired encounters. |
| Episode return and outcomes | Undiscounted return per channel and weighted total, episode steps, success, static/moving collision, timeout, arena exit, minimum clearance, path length and time to goal | Save one row per completed training episode. Every 50 updates, show means and outcome counts/rates for the latest 256 completed episodes **per room preset**. Also show median and 10th percentile of minimum clearance. |
| Actor and critic optimization | Clipped actor surrogate before entropy, entropy in nats, approximate PPO KL and clip fraction, actor and critic gradient norms before clipping, gradient clipping rate, normalized value loss per critic, and denormalized value MAE and explained variance against the current rollout return target | Save one summary per update. Aggregate minibatch metrics by sample count and show the latest 50 updates plus a 500-update trend. Report per-critic values and their mean. Keep the summed critic loss as an implementation diagnostic because its scale grows with critic count. |
| Advantages, ensembles and gradient surgery | Raw advantage mean and SD per channel and after aggregation. On probe batches, log per-channel gradient norms and pairwise cosines, fraction with negative cosine, near-zero gradient rate, PCGrad projection frequency and pre/post projection norm, and ensemble residual correlation where defined. | Save advantage summaries each update. Probe one prespecified minibatch every 10 updates with an isolated RNG stream and summarize over the latest 500 updates. Use separate frozen-policy evaluations from §5 for claims about value accuracy and gradient conflict by encounter phase. |
| Platform and run health | Simulated transitions per wall-clock second, rollout and update time, evaluation time, peak GPU memory, and nonfinite reward, value, loss or gradient counts | Save per-update timing and health counters, with a 50-update throughput summary. Record evaluation time separately. Flag nonfinite values immediately, retain the update and seed ID, and apply the frozen failure policy. |
| Fixed-checkpoint performance | Success, collision, timeout, exits, clearance and efficiency on the development bank, overall and by room preset | Evaluate at initialization, every 5% of the planned transition budget and the final checkpoint, at the same transition counts across arms. Keep each checkpoint's raw episode results and intervals. Open the locked bank only after configuration and checkpoint selection rules are frozen, following §7. |

Key logs by run, seed, update and transition count. Link episode and probe rows
to the scenario, checkpoint and rollout IDs where applicable. Save replayable
checkpoints at the evaluation cadence for the detailed analysis in §5. Label episode return separately
from reward per step so changes in episode length are visible. Use the actual
denominator for partial windows and show episode counts alongside rates. Leave
empty and undefined values missing. Compute rates from event counts, with
preset-specific windows kept alongside the pooled training curve.
Average training performance across seeds only after computing the summaries
within each seed. Use raw paired checkpoint evaluations for tables, intervals
and learning-curve area. Smoothed training curves are for monitoring.

## 9. Execution gates and recreation

1. **Reference and correctness.** Use saved stage-one port checkpoints for native
   reference comparisons as needed, labeling their actual training budgets. Build
   the common adapter for the existing mixed rooms. Check that lidar and collision
   geometry agree with room motion and resizing. Run fixture tests for hover, attitude
   command signs and wraparound, tracking and saturation, moving-contact geometry,
   reward sums, deterministic obstacle traces, observation history resets, event order,
   the final transition, GAE masks, the mean reduction axes and actor gradient
   equivalence under the sum control. Compare contact fixtures with physics. Verify
   the monitoring windows from synthetic reward, update and episode log rows.
2. **Development only.** Propose three independent seeds per core arm with equal
   checkpoints and episode banks. Calibrate baseline learning, map difficulty,
   evaluation variance and throughput on development layouts. Check that flown
   reference routes are feasible. Inspect paired runs and determine whether an
   encounter feature warrants a focused test. Freeze base preset weights, episode
   counts, sample budgets, thresholds, contrasts, configs, code revision and test-bank
   hashes. Use versioned log directories and preserve previous attempts.
3. **Confirmation.** Budget initially for 12 independent seeds per core arm (96
   training runs), subject to development precision and measured cost. Simulate the
   planned paired analysis using development variance at the seed/map level to check
   what intervals are feasible for the practical margins. Choose the final count
   once. If the compute budget cannot resolve the primary comparisons, reduce scope
   before opening the test bank and report remaining comparisons as exploratory.
   At 256 drones × 32 steps, 5,000 updates would be 40.96 million transitions per
   run, or about 3.93 billion across 96 runs. That is a reference scale. Set the
   benchmark budget from observed learning and throughput, with GPU-hours, evaluation
   time and disk estimates recorded before launch. No new sweep is authorized by this plan.
4. **Focused follow-up, if warranted.** Freeze the candidate feature and its
   manipulation, matched scenarios and analysis before evaluating newly generated
   or handcrafted layouts. Keep these results separate from the base benchmark.
5. **Release and clean rerun.** Publish a pinned MC-NAV source snapshot and license
   notes, the upstream D-NAV revision and checkpoint hash, a redistributable build
   recipe or installation instructions for the simulator and permitted assets,
   driver compatibility and an image digest where distributable. Lock exact Python
   dependencies, including the lab's extra packages, and capture resolved configs,
   seed-purpose mappings, map/trace manifests, weights, outcome logs, analysis scripts
   and reference tables. Provide commands for map regeneration, one small Docker
   run, held-out evaluation and figure/table generation. Verify the artifact from a
   clean checkout with a second process or independent Docker host. Check scenario
   equality, trajectory or metric agreement within documented tolerances, and published
   aggregate reconstruction. Record build limitations and GPU nondeterminism.

**Current reproducibility status.** The upstream reference is identifiable and the lab
can run the port in Docker. MC-NAV currently has no committed revision, the active
lab image is a local tag with extra packages in a mounted cache, and there is no frozen
UAV benchmark manifest or complete training runner for these arms. The paper-port
resume restarts simulator history and reseeds random streams, so an interrupted run
is not equivalent to uninterrupted training. Implement and verify full rollout-boundary
continuation including RNG, optimizer and environment state, or restart confirmation
seeds from the beginning and record the attempts. At present, third-party recreation of
a benchmark result is unverified. [Docker runner](../scripts/docker_run.sh) ·
[Trainer](../src/learn/train.py) · [Dependencies](../requirements.txt)

**Lab workflow.** Run simulation, tests and training in containers on the lab PC under
`~/rcpenn28-work/mc-nav` using the existing Isaac Sim 6.0 image and GPU passthrough.
Check and report available disk first. The runner requires at least 25 GB free. Respect
the shared machine's concurrency limits and leave raw frames on the lab PC. The next
implementation milestone is wiring the existing mixed rooms into the common D-NAV
environment adapter, followed by scenario manifests and the correctness gate.
