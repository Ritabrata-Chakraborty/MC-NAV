# Prompt for running the benchmark unattended

Paste the block below into a new Claude Code session opened in this project. The laptop has to stay
awake with the lab tunnel up (`connect-lab --tunnel-only`). Runs already started continue without it.

```text
Run the MC-NAV benchmark on the lab PC without me. I am not available, so decide by the rules below
and do not wait for answers. Read CLAUDE.md, HANDOFF.md and docs/RUN_PROMPT.md first.

1. Check with scripts/status.sh that no mcnav container is running and results/ holds no runs. Start
   scripts/lab_sync.sh watch in the background on this laptop, so GIFs and plots arrive here.
2. Start `single` seed 0 fresh, from update 0 to 5,000: scripts/run_group.sh single 0 on the lab.
   If it stops early, the same command resumes it. Never start a run twice.
3. After every 500 updates of each run, give me an update: the time to completion (hours left and
   the clock time it should finish), arrivals, crashes and timeouts in training and on the held-out
   maps, the trend since the last update, GPU, CPU, RAM and disk use, and anything odd in the GIFs,
   plots or logs. When flight diagnostics are available, add RMS and peak jerk on arrivals,
   near-surface exposure, low-speed time in open space, early collisions and powered inversions
   on downhill arrivals. Check timeouts for progress toward the assigned goal. Also add the
   update to results/UPDATES.md. Wait with a background command, not by polling.
4. When a run ends, follow "Decisions" in docs/RUN_PROMPT.md, write the reason to HANDOFF.md, and
   start the next runs.
5. If a run crashes, read its log, fix the cause, run the tests and resume. If the lab is
   unreachable, keep retrying; its runs go on by themselves.
6. Keep the disk rule in docs/RUN_PROMPT.md. Do not open the test maps, change the maps or the
   reward, touch other people's files or processes, or commit.
```

## Decisions

The thresholds are Claude's proposal. All numbers are held-out (development) flights.

**Has `single` learned the task?** Yes, if at update 5,000 it arrives in at least 60% of the flights
on the three sparsest densities and 30% of all flights.

- **Yes:** start the other methods with the same settings.
- **No, but still improving** (arrivals up by 5 points or more over the last 1,000 updates): start again
  with more updates, `UPDATES=10000 RESULTS=results/long`. The curriculum stretches with it, so the
  5,000-update run cannot simply be continued.
- **No, and flat:** change one setting at a time and pilot it to update 1,000 on the full curriculum.
  Learning rate first: `LR=2e-4 STOP=1000 RESULTS=results/lr_2e-4`, then `1e-4`. Take the best to 5,000.
- **Three settings failed:** stop, and write down what the flights do wrong and what to try next. The
  reward is the user's decision.

Whatever `single` ends up with applies to every method, or the comparison is not fair.

## Method order

Up to three runs at a time, seed 0:

1. `ensemble_mean`, `mc_sum`, `dnav`
2. `mc_ensemble`, `single_wide`, `mc_wide`
3. `mc_loss_sum`, `mc_pcgrad`, `mc_norm`
4. `mc_gamma`, `mc_norm_gamma`, `mc_lagrange`
5. `ensemble_min`, `mc_cagrad`, `mc_mgda`
6. `mc_upgrad`, `mc_config`

Then seeds 1 and 2 of the methods in groups 1 to 3 and of `single`.

## Disk

`docker_run.sh` refuses to start below 25 GB free on the lab. Below 35 GB:

1. `scripts/lab_sync.sh pull`, then check that a second pull copies nothing.
2. On the lab, delete from finished runs `last.pt` and every `iter_N.pt` except the newest. Then, if
   needed, the finished runs themselves.
3. Never delete other projects' files or images. If the laptop falls below 20 GB, keep only the
   newest checkpoint of each finished run there too.
