<h1 align="center">MC-NAV: When Do Multiple Critics Help Quadrotor Navigation?</h1>
<h3 align="center">Fast Flight from Lidar to Thrust and Body Rates Among Static, Moving and Resizing Obstacles</h3>

<p align="center">
  <a href="https://scholar.google.com/citations?user=JikCewwAAAAJ&hl=en"><b>Ritabrata Chakraborty</b></a>
</p>

<p align="center">
  <a href="https://ritabrata-chakraborty.github.io/MC-NAV/"><img src="https://img.shields.io/badge/Project-Page-0F6B5C?logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://drive.google.com/file/d/1xkp36tXab7AsivJLBljpXlX7n_Aoz0Eg/view?usp=drive_link"><img src="https://img.shields.io/badge/Paper-PDF-B31B1B?logo=googledrive&logoColor=white" alt="Paper"></a>
  <a href="https://drive.google.com/file/d/1vKdGuoGQyZHCY1pluNR9ND1obW3V9BtE/view?usp=drive_link"><img src="https://img.shields.io/badge/Supplement-PDF-6A4C93?logo=googledrive&logoColor=white" alt="Supplement"></a>
  <img src="https://img.shields.io/badge/IEEE%20TAI-Submitted-00629B?logo=ieee&logoColor=white" alt="Submitted to IEEE TAI">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/NVIDIA-Warp-76B900?logo=nvidia&logoColor=white" alt="NVIDIA Warp">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Non--Commercial%20Research-555555" alt="License: non-commercial research"></a>
</p>

<table align="center">
  <tr>
    <td><img src="assets/flight_09.gif" width="270" alt="Flight through a room that is 0.9% full"></td>
    <td><img src="assets/flight_24.gif" width="270" alt="Flight through a room that is 2.4% full"></td>
    <td><img src="assets/flight_36.gif" width="270" alt="Flight through a room that is 3.6% full"></td>
  </tr>
  <tr>
    <td align="center">0.9% of the volume filled</td>
    <td align="center">2.4% filled</td>
    <td align="center">3.6% filled</td>
  </tr>
</table>

<p align="center"><em>One trained policy (<code>mc_gamma</code>) at three obstacle densities, in real time. Gray blocks stand still, teal ones move,<br>orange ones resize and purple ones do both. The yellow ring is the goal.</em></p>

## Overview

A drone in clutter should reach its goal, touch nothing and fly smoothly. Reinforcement learning usually adds these aims into one reward and trains one critic to predict it. Many robot controllers instead train one critic per aim, and it often stays unclear whether a gain comes from splitting the reward, from the additional networks, or from giving each critic its own time horizon.

MC-NAV separates these causes. All methods share the policy network, the reward terms, the obstacle schedule and the amount of experience; only the critics differ. Two controls complete the comparison: a single critic with tuned discount and reward weights, and three critics that all predict the same total reward.

## Task

| Part | Description |
|---|---|
| **World** | Closed 40 m cubes with static, moving and resizing blocks, at ten densities from 0.9% to 3.6% of the volume |
| **Goal** | Come within 0.5 m of a goal at least 15 m away within 20 s; any contact ends the flight |
| **Observation** | A 10 m lidar image, the drone's own motion, the goal and the time left, in a frame aligned with the route |
| **Action** | Collective thrust and three body rates at 50 Hz, tracked by a rate controller at 200 Hz |
| **Reward** | Three channels: goal (progress and arrival), safety (clearance and collisions), effort (rough control) |
| **Simulation** | Batched rigid-body flight, moving obstacles and lidar on one GPU, in PyTorch and Warp; 4,096 drones in parallel |

<p align="center"><img src="assets/rooms.png" width="820" alt="Three rooms with 0.9%, 2.4% and 3.6% of their volume filled by colored blocks"></p>

The reward comes in three settings: **Normal** pays for speed up to 6 m/s, **Smooth** triples the weight of the effort channel, and **Fast** pays for speed up to 9 m/s.

## Methods

| Name | Critics | Discounts |
|---|---|---|
| `single` | One, on the total reward | Shared |
| `total_3` | Three, all on the total reward, averaged | Shared |
| `mc_sum` | One each for goal, safety and effort | Shared |
| `mc_gamma` | One each for goal, safety and effort | One per critic |
| `mc_norm` | As `mc_sum`, with adaptive channel weights | Shared |
| `mc_pcgrad` | As `mc_sum`, with conflicting policy gradients projected (PCGrad) | Shared |

## Repository Layout

| Path | Contents |
|---|---|
| `config.py` | Task, reward settings, PPO, methods, maps and density schedule |
| `maps/` | Obstacle maps: 80 for training, 20 for development and 40 for testing |
| `src/maps/` | Map generator, usable on its own ([README](src/maps/README.md)) |
| `src/env/` | Rigid bodies, rotors and rate controller, lidar, observations, episodes and reward |
| `src/learn/` | PPO with every critic structure, hindsight add-on, training and evaluation |
| `src/study/` | Stages of the study and its decision rules |
| `src/draw/` | Plots and flight GIFs |
| `src/tests/` | Unit tests |
| `scripts/` | Docker, run queue and file sync |

## Setup

An NVIDIA GPU is required. Run everything from the repository root.

```bash
git clone https://github.com/Ritabrata-Chakraborty/MC-NAV.git && cd MC-NAV
pip install -r requirements.txt          # install PyTorch for your CUDA version first
python -m pytest -q src/tests
```

To work in Docker instead, set `IMAGE` to an image with PyTorch and Warp. `scripts/docker_run.sh COMMAND` then runs any command with GPU access, even without the NVIDIA Container Toolkit.

## Usage

Train one method, then evaluate it on the development maps and draw three flights:

```bash
python -m src.learn.train demo/mc_gamma_s0 --method mc_gamma --setting fast --seed 0 --updates 800
python -m src.learn.evaluate results/demo/mc_gamma_s0 --gifs 3
```

Any parameter can be changed with `--set`, for example `--set ppo.gamma=0.9975 task.effort_weight=3.0`. An interrupted run resumes with the same command.

Run the whole study. Finished runs are skipped, so the same command continues a phase:

| Phase | Command | Purpose |
|---|---|---|
| `no_her` | `python -m src.study.stages no_her` | Screen all methods, tune the single critic, confirm with new seeds |
| `follow_up` | `python -m src.study.stages follow_up` | Hindsight add-on for the main methods, then more seeds |
| `effort` | `python -m src.study.stages effort` | Stronger effort weights for the single critic |

Add `--list` to print the runs of a phase without starting them, and `scripts/queue.sh PHASE` to run it in a detached container. `python -m src.draw.plot` draws the plots of all finished runs.

## Scope

All flights are simulated, without air drag, motor noise or sensor delay. Nothing here has been tested on a real drone.

## Citation

```bibtex
@misc{chakraborty2026mcnav,
  title  = {{MC-NAV}: When Do Multiple Critics Help Quadrotor Navigation?},
  author = {Chakraborty, Ritabrata},
  year   = {2026},
  note   = {Submitted to IEEE Transactions on Artificial Intelligence}
}
```

## License

Released under the [MIT License for Non-Commercial Research Use](LICENSE).
