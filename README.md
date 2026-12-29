# MC-NAV

When are multiple critics useful for teaching a quadrotor to fly through static and moving obstacles,
and can a single critic do the same with other discounts and reward weights?

The policy sees a lidar image and commands thrust and body rates at 50 Hz. Training runs in a batched
GPU simulator written in PyTorch and Warp. This is work in progress: results rest on two training
seeds and development maps, and nothing here has been tested on a real drone.

[Project page with flights and results](https://ritabrata-chakraborty.github.io/MC-NAV/)

## Methods

All methods share the actor, the reward terms and the learner settings. Only the critics differ.

| Name | Critics |
|---|---|
| `single` | One critic on the total reward |
| `total_3` | Three critics, all on the total reward, averaged |
| `mc_sum` | One critic each for goal, safety and effort |
| `mc_gamma` | As `mc_sum`, with a discount for each critic |
| `mc_norm` | As `mc_sum`, with adaptive channel weights |
| `mc_pcgrad` | As `mc_sum`, with conflicting policy gradients projected |

## Layout

- `config.py`: task, reward, learner, methods, maps and density schedule
- `maps/`, `src/maps/`: obstacle maps and their generator
- `src/env/`: simulator, lidar, observations, reward and flight measures
- `src/learn/`: PPO learner, critics, hindsight add-on, training and evaluation
- `src/study/`: the stages of the study and its decision rules
- `src/draw/`: plots and flight GIFs
- `scripts/`: Docker, run queue and file sync

## Run

Python runs from the repository root, with the packages of `requirements.txt` and an NVIDIA GPU.
`scripts/docker_run.sh CMD` runs a command in a container; set `IMAGE` to one with PyTorch and Warp.

```bash
python -m pytest -q src/tests
python -m src.study.stages no_her --list     # the runs of the study
scripts/queue.sh no_her                      # run or continue them in Docker
python -m src.learn.evaluate results/no_her/confirm/fast/mc_gamma_s100 --gifs 3
python -m src.draw.plot                      # plots of all finished runs
```

## Earlier work

- [Iteration 1](https://github.com/Ritabrata-Chakraborty/MC-NAV/tree/main), with its
  [results](https://github.com/Ritabrata-Chakraborty/MC-NAV/releases/tag/iteration-1-results)
- [Iteration 2](https://github.com/Ritabrata-Chakraborty/MC-NAV/tree/temp)
- [Earlier velocity-control code](https://github.com/Ritabrata-Chakraborty/MC-NAV/tree/tai2026)
