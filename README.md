# MC-NAV

On `agile`, follow the [Agile Flight Plan](docs/AGILE_FLIGHT_PLAN.md) and the
[pilot runbook](docs/RUN_PROMPT.md). Start with `STOP=1000 scripts/run_group.sh mc_sum 0`
on the lab. The legacy benchmark and other training arms are on `main`.

> This repository previously held the code of *Multi-Critic Off-Policy Reinforcement Learning for Quadrotor Velocity
> Control in Unknown Indoor Environments* (IEEE TAI 2026). That code is at the [`tai2026` tag](https://github.com/Ritabrata-Chakraborty/MC-NAV/tree/tai2026).

A benchmark of critic structures and gradient-combination methods for quadrotor navigation among static and moving
obstacles. The policy commands collective thrust and body rates at 50 Hz, with no attitude or velocity controller to
help it. The question is which method works under which condition, not whether one method wins overall.

![mc_sum reaches a goal 36 m away in a 3.3% dense room](assets/mc_sum_flight.gif)

> **Work in progress.** Every result below comes from one training seed and from the development maps. The test maps
> have not been used. Do not cite the numbers as final.

## Task

- **World:** closed 40 m rooms with static, moving and resizing blocks, at ten densities from 0.9% to 3.6%.
- **Goal:** fly from a start to a goal within 20 s. Touching a block or a side of the room ends the flight.
- **Sensing:** a 10 m lidar and the drone's own state.
- **Simulation:** Isaac Sim 6.0 (PhysX) runs the drone at 200 Hz. Lidar, obstacle motion and collision checks run as
  batched tensors on the GPU.
- **Training:** PPO, 5,000 updates of 256 drones by 32 steps (41 million steps), from sparse to dense rooms.

The reward has three channels: goal, safety and effort. See [docs/REWARD_DESIGN.md](docs/REWARD_DESIGN.md).

## Methods

All methods share the environment, network sizes, seeds and training settings. They differ only in `MethodConfig` in
[config.py](config.py).

| Group | Methods |
|---|---|
| One scalar critic, or an ensemble of them | `single`, `single_wide`, `ensemble_mean`, `ensemble_min` |
| One critic per reward channel, advantages summed | `mc_sum`, `mc_ensemble`, `mc_wide`, `mc_gamma` |
| The same, with each channel's advantage normalized first | `mc_norm`, `mc_norm_gamma`, `mc_lagrange` |
| One actor gradient per channel, normalized, then combined | `mc_loss_sum`, `mc_pcgrad`, `mc_cagrad`, `mc_mgda`, `mc_upgrad`, `mc_config` |
| Reference: actor and critic share an encoder, as in D-NAV | `dnav` |

## Preliminary results

Share of 160 development flights that arrived, as the mean of the five checkpoints from update 4,000 to 5,000. "Sparse"
is the three sparsest densities. Seed 0 only.

| Method | All densities | Sparse |
|---|---:|---:|
| `mc_sum` | 65.6% | 83.3% |
| `ensemble_mean` | 56.0% | 80.0% |
| `mc_ensemble` | 51.8% | 79.6% |
| `mc_wide` | 47.4% | 66.2% |
| `single` | 43.6% | 69.6% |
| `single_wide`, `dnav`, `mc_norm`, `mc_loss_sum`, `mc_pcgrad` | 0% | 0% |

The methods at 0% fail in different ways. `single_wide` hovers until the time runs out. `mc_norm`, `mc_loss_sum` and
`mc_pcgrad` crash within about 1.5 s. All three normalize each channel's advantage separately, which is the suspected
cause and has not been confirmed. The remaining methods have not finished training.

## Running the Agile Pilot

The lab scripts read the training machine from `LAB_HOST` (`user@host`) and `LAB_DIR`.

Training needs an NVIDIA GPU and a Docker image with Isaac Sim 6.0 (Python 3.12). The image is not included:
[scripts/docker_run.sh](scripts/docker_run.sh) expects a local one named `jackal-sim:jazzy-isaac6`.

```bash
STOP=1000 scripts/run_group.sh mc_sum 0                            # first screening stage
scripts/docker_run.sh python -m src.learn.train --seed 0
scripts/docker_run.sh python -m src.tests.evaluate results/agile/mc_sum_s0 --split dev
scripts/docker_run.sh python -m src.draw.plot --results results/agile --out results/agile/plots
scripts/docker_run.sh python -m pytest -q -p no:cacheprovider src/tests
```

Running `run_group.sh mc_sum 0` after screening resumes the same run to 5,000 updates.

## Layout

| Path | Contents |
|---|---|
| [config.py](config.py) | Task, reward, PPO settings, methods, map splits and curriculum |
| [src/env/](src/env/) | Episodes, obstacle worlds, lidar, drone physics and the rate controller |
| [src/learn/](src/learn/) | PPO, gradient aggregators and training |
| [src/maps/](src/maps/) | Self-contained room generator with Gazebo and Isaac writers |
| [src/dnav/](src/dnav/) | D-NAV's lidar encoder and released policy, for reference |
| [src/draw/](src/draw/) | GIFs and plots |
| [src/tests/](src/tests/) | Tests and evaluation |
| [maps/](maps/) | The benchmark's rooms |
| [docs/](docs/) | Benchmark plan and reward design |

Checkpoints and raw results are not in the repository.

## Acknowledgments

The gradient combiners come from [TorchJD](https://github.com/SimplexLab/TorchJD). The lidar encoder and the reference
policy follow [D-NAV](https://github.com/qinliangql/D-NAV).
