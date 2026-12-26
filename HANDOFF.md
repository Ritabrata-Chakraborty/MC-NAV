# Handoff

- **Outcome:** a UAV navigation benchmark of critic structures and gradient combination with
  thrust and body-rate commands, in closed 40 m rooms (`docs/BENCHMARK_PLAN.md`, a proposal).
- **How to run and report:** `docs/RUN_PROMPT.md` holds the prompt, the decision rules and the
  method order. `scripts/status.sh` shows progress, lab use and disk.
- **Agile pilot available (2026-12-26):** `REWARD_PRESET=agile scripts/run_group.sh mc_sum 0`
  creates a run under `results/agile/`. It uses a terminal 20 s deadline, an observed clock,
  +55 arrival, −15 contact, −9 timeout, a cubic proximity cost and bounded measured jerk cost.
  Pilot gains and learned 180° powered descents still need paired development evaluation.
  Monitoring now records jerk, clearance exposure, low-speed time, inversion and powered
  descent. The lab Docker suite passed 145 tests and the agile preset completed a 10-update
  Isaac smoke run in `temp/agile-telemetry-check`. [Pilot plan](docs/AGILE_FLIGHT_PLAN.md)
- **Monitoring check:** a fresh legacy `mc_sum` checkpoint-5,000 replay recorded 101 arrivals
  in 160 development flights and a median RMS jerk of 78.0 m/s³ on arrivals. The motion plots
  and replay JSON are in `results/agile_monitoring_preview/` on the laptop.
- **Running:** seed 0, default settings, containers `mcnav-METHOD_s0`, `mcnav-eval_METHOD`: `mc_cagrad`
  (since 2026-12-26 06:00), `mc_mgda` (07:07), `mc_upgrad` (10:37). If one stops early,
  `scripts/run_group.sh METHOD 0` on the lab resumes it. Next free slot: `mc_config`, then seeds 1 and 2 of
  groups 1-3 and `single` ("Method order" in `docs/RUN_PROMPT.md`). Reports every 500 updates are in
  `results/UPDATES.md`. Started by the standing order, since the new reward is not decided.
- **`ensemble_min` s0 finished 2026-12-26 ~10:36:** 5,000 updates, 21 evaluations, no NaN or traceback. Held-out
  48.8% at 5,000, 75.0% on sparse maps; mean from 4,000 on 48.6% (sparse 71.7%), above `single` (43.6%) and below
  `mc_sum`, `ensemble_mean`, `mc_ensemble`. It times out in 14.9% of held-out flights on that mean, `single` in 0.1%.
- **`mc_norm_gamma` s0 finished 2026-12-26 ~06:45:** 5,000 updates, 21 evaluations, no NaN or traceback. 0 of 160
  held-out arrivals at 5,000, 100% crashes; did not learn the task.
- **`mc_mgda` speed fix, 2026-12-26:** it ran at 86 s per update (about 5 days). TorchJD's MGDA solver reads
  back from the GPU at every iteration, 0.4 to 0.9 s a call with other runs on the card. `src/learn/aggregators.py`
  now gives it the 3x3 gramian on the CPU: 8 s per update, the same direction (difference 0.0 on test gradients),
  138 lab tests pass. The first start (10 updates) was removed and the run restarted from 0.
- **`mc_gamma` s0 finished 2026-12-26 ~05:55:** 5,000 updates, 21 evaluations, no NaN or traceback. Held-out
  36.9% at 5,000, 68.8% on sparse maps; mean from 4,000 on 38.2% (below `single`, 43.6%). It learned the task
  by the rule (30% of all, 60% sparse), so `mc_cagrad` took its slot.
- **`mc_cagrad` crash, fixed 2026-12-26:** it died twice in update 1 while recording the CUDA graphs ("legacy
  stream depend on a capturing blocking stream"). The step's log values still held their autograd graph from
  the eager steps; `_backward` in `src/learn/ppo.py` now detaches them, which changes no number. Which object
  held the log, and why only with CAGrad, is unknown. 138 lab tests pass. Only `ppo.py` was copied to the lab:
  the laptop's `config.py` and `train.py` are newer than the lab's (another session) and were left alone.
- **`mc_lagrange` s0 finished 2026-12-26 ~04:56:** 5,000 updates, 21 evaluations, no NaN or traceback. It hovers:
  0 of 160 held-out arrivals at 5,000 (159 timeouts, 1 moving-obstacle hit), 4 arrivals over all evaluations,
  11 training arrivals in the whole run. It did not learn the task, so `ensemble_min` took its slot.
- **Group 3, seed 0, finished 2026-12-25 (19:38 to 20:47):** `mc_norm`, `mc_loss_sum`, `mc_pcgrad` reached 5,000 and
  never learned: 0 held-out arrivals in all 21 evaluations, about 100% crashes throughout. See below.
- **Next runs start only while a Claude session is open.** The session ended on 2026-12-24 before 10:00, so the lab
  was idle from 17:37 to 12:11 the next day.
- **Groups 1 and 2, seed 0** (mean held-out arrivals of the checkpoints from 4,000 on): `mc_sum` 65.6%,
  `ensemble_mean` 56.0%, `mc_ensemble` 51.8%, `mc_wide` 47.4%, `single` 43.6%, `single_wide` and `dnav` 0%. One seed
  each, so the order may still be luck.
- **Reward problem (user, 2026-12-25): waiting pays too well.** Arrival pays most (30), but a timeout has no penalty
  (`channel_rewards` in `src/env/acro.py`; `nav_env.py` treats it as a cut-off, so the value continues).
  Hovering costs only the time cost of 0.15 per s, about 2.5 discounted, against 7 for a crash. The progress
  shaping cancels over a flight, so until arrivals are frequent (about 16%, `docs/REWARD_DESIGN.md`) hovering is
  the best option. `single_wide` seed 0 ended there: 17 training arrivals by update 1,000 (`single` 2,443,
  `mc_wide` 6,832), then 90.6% timeouts at 5,000. Its critic width may add to it; one seed cannot tell.
  - **Not changed.** The reward is the user's decision, and a new one means repeating every run.
  - **To weigh:** a penalty for timing out, or a higher time cost. Running costs must stay below the crash cost,
    or crashing early pays (`docs/REWARD_DESIGN.md`, "Incentive checks"), so the crash cost may have to rise too.
  - **Pilot design:** `docs/AGILE_FLIGHT_PLAN.md` records the implemented opt-in costs, measured
    flight diagnostics and the planned advantage-scaling comparison. The running benchmark uses
    the legacy payout and timeout behavior.
- **Methods with per-channel normalization learn to crash quickly** (2026-12-25, seed 0, seen from update 400 to 5,000):
  `mc_norm`, `mc_loss_sum` and `mc_pcgrad` crash in 100% of the training flights, after about 1.3 s, and flights get
  shorter. Likely cause: each channel's advantage is scaled to the same spread, and crashing early saves cost in
  the goal and effort channels, so two channels outvote safety. `mc_sum`, without that scaling, is fine. The other
  methods with `norm="channel"` are at risk too: `mc_norm_gamma`, `mc_lagrange`, `mc_cagrad`, `mc_mgda`, `mc_upgrad`,
  `mc_config`. `docs/REWARD_DESIGN.md` checked the incentives only for the summed reward. Nothing changed yet.
  `mc_lagrange` at update 500 fits this: its safety weight rose to the limit of 10 and it hovers (63% timeouts, 37%
  crashes, no arrivals) instead of crashing at once. `mc_norm_gamma` at 500 crashes like `mc_norm`.
  `mc_gamma`, the same method without the scaling, learns (5.9% in training at 500).
- **Decision on `single`, 2026-12-24:** learned the task by the rule, so every method runs with the default
  settings (5,000 updates, learning rate 5e-4). Held-out at update 5,000: 64.6% of the flights on the three
  sparsest densities (60% needed, passed by 2 of 48 flights) and 39.4% of all (30% needed).
- **Open concern:** some runs get worse after update 3,750, when the map mix stops changing. Held-out arrivals
  of `single` fell from 58.1% to 39.4%, of `ensemble_mean` from 66.9% to 56.2%. `mc_sum` held its level
  (63 to 71%, one dip to 61%). Cause unknown. Large policy steps look unlikely: `ensemble_mean` has the
  smallest. Compare methods by the mean of the checkpoints from 4,000 on, not only by the last one.
- **`dnav` did not learn the task** (2026-12-24): 0 of 160 held-out arrivals at 5,000, never above 1.9%, while
  `single` reached 39.4% with the same settings. Its shared encoder is the suspected cause, not proven;
  `src/learn/ppo.py` was read and shows no bug. It was the only method of its kind, so the others went on.
- **Authority (user, 2026-12-24):** run unattended. Finish `single`, repeat it with more updates or other
  settings if needed, otherwise go on to the other methods. When the lab disk fills, move results to
  the laptop; old checkpoints may be deleted. The test maps stay unopened. No commits yet; the user
  has not asked for one.
- **Limits:** lab work only in Docker under `~/mc-nav`, no global changes there.
- **Owner:** Claude edits. One session at a time.
- **Decisions (user):** body-rate control only; the reward in `docs/REWARD_DESIGN.md`; one seed per
  method for now, so a difference between methods may still be luck; `results/isaac_preview` stays.
- **Verified on the lab, 2026-12-24:** all tests pass, all 18 methods learn the toy world, and training,
  resuming and evaluation work end to end.
- **Known limits**
  - Evaluation does not repeat exactly (cause unknown): the same checkpoint flown twice gave the same
    outcome in 104 of 160 flights, with overall crash rates of 78 to 83% over seven repeats. Do not
    compare single flights, or differences of a few points.
  - About half the samples hit PPO's clipping limit and KL is 0.04 to 0.05. This suggests too large
    policy steps, which a lower learning rate would test.
- **Open choices for the user:** PopArt-style rescaling of the critic heads and 512-sample minibatches
  (both suggested by GPT Sol; both change the learner).
- **Not built:** static-geodesic path efficiency and paired statistics (`docs/BENCHMARK_PLAN.md`).

## Run log

| Run | Settings | Result |
|---|---|---|
| `single` s0 | default | finished 02:58; held-out 39.4% arrived, 64.6% on sparse maps (best 58.1% at 3,750) |
| `dnav` s0 | default | finished 07:13; held-out 0% arrived, 0% on sparse maps (best 1.9% at 1,500) |
| `mc_sum` s0 | default | finished 09:29; held-out 63.1% arrived, 83.3% on sparse maps (best 70.6% at 4,750) |
| `ensemble_mean` s0 | default | finished 09:45; held-out 56.2% arrived, 83.3% on sparse maps (best 66.9% at 3,500 and 3,750) |
| `mc_ensemble` s0 | default | finished 2026-12-24 17:37; held-out 53.1% arrived, 81.2% on sparse maps (best 55.6% at 3,750) |
| `single_wide` s0 | default | finished 2026-12-24 14:27; held-out 0% arrived, 90.6% timed out (best 1.2% at 2,750) |
| `mc_wide` s0 | default | finished 2026-12-24 16:45; held-out 46.2% arrived, 62.5% on sparse maps (best 53.1% at 4,000) |
| `mc_loss_sum`, `mc_pcgrad`, `mc_norm` s0 | default | done 2026-12-25; 0% held-out arrivals, about 100% crashes |
| `mc_lagrange` s0 | default | finished 2026-12-26 04:56; held-out 0% arrived, 99% timed out |
| `mc_gamma` s0 | default | finished 2026-12-26 05:55; held-out 36.9% arrived, 68.8% on sparse maps (best 44.4% at 4,500) |
| `mc_norm_gamma` s0 | default | finished 2026-12-26 06:45; held-out 0% arrived, 100% crashed |
| `ensemble_min` s0 | default | finished 2026-12-26 10:36; held-out 48.8% arrived, 75.0% on sparse maps (best 53.8% at 4,750) |
| `mc_cagrad` s0 | default | running since 2026-12-26 06:00 |
| `mc_mgda` s0 | default | running since 2026-12-26 07:07 |
| `mc_upgrad` s0 | default | running since 2026-12-26 10:37 |

## IEEE TAI manuscript snapshot

- **Artifacts:** the revised seven-page PDF, editable LaTeX archive, and 34,400-flight development
  supplement are in `docs/paper/`. Generate paper tables and figures with `src.draw.paper`.
- **Evidence:** the 23:14 EST snapshot on 2026-12-25 includes 215 development evaluations,
  ten complete seed-0 runs, and three in-progress runs. The 250-update evaluations for
  `mc_gamma` and `mc_lagrange` are included. The lab had 65 GB free at the last sync.
- **Revision:** adapted PaperOrchestra's evidence review, section refinement, and side-by-side
  comparison using the signed-in Codex CLI. Added actor-objective diagram, matched-room sensitivity,
  unconditional flight durations, and observed timeout progress. The paper remains a single-seed
  development study and the test rooms remain reserved.
- **Verification:** rechecked the data and clipping identity, visually inspected all seven
  IEEEtran pages, and compiled the extracted source archive independently.
