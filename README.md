# MC-NAV Agile Flight

This branch runs the version 2 pilots for quadrotor navigation among
static and moving obstacles. The policy commands collective thrust and body
rates at 50 Hz. The pilot measures arrival, collision, timeout, translational
jerk, clearance and powered 180° descents with recovery.

- [Agile Flight Plan](docs/AGILE_FLIGHT_PLAN.md)
- [Reward and Episode Semantics](docs/REWARD_DESIGN.md)
- [Pilot Runbook](docs/RUN_PROMPT.md)
- [Current Handoff](HANDOFF.md)

## Run the Pilot

Run Isaac Sim training and evaluation in Docker on the lab machine. Use the
existing `jackal-sim:jazzy-isaac6` image with GPU access.

```bash
STOP=1000 scripts/run_group.sh mc_sum 0
STOP=1000 RESULTS=results/agile/single scripts/run_group.sh single 0
STOP=1000 SHORT_ROUTE_SHARE=0.25 scripts/run_group.sh mc_sum 0
scripts/docker_run.sh python -m pytest -q -p no:cacheprovider src/tests
```

To follow the pilot from the laptop, set `LAB_HOST` and `LAB_DIR` for the lab
project and run `scripts/lab_sync.sh agile`. The dashboard, logs, checkpoints
and paired figures are pulled under `results/agile/`. The local
`results/iteration1/` folder holds the full iteration 1 result tree for comparison.

## Iteration 1 Archive

The first benchmark code and browsable training and development results are
on [main](https://github.com/Ritabrata-Chakraborty/MC-NAV/tree/main).
Download the legacy checkpoints, tracks, GIFs and full artifact tree from
the [Iteration 1 Results release](https://github.com/Ritabrata-Chakraborty/MC-NAV/releases/tag/iteration-1-results).

The older *Multi-Critic Off-Policy Reinforcement Learning for Quadrotor Velocity
Control in Unknown Indoor Environments* code is at the
[`tai2026` tag](https://github.com/Ritabrata-Chakraborty/MC-NAV/tree/tai2026).
