# MC-NAV

Benchmark of critic structures and gradient-combination methods for UAV navigation
among static and moving obstacles, with thrust and body-rate commands so that it can fly
acrobatically. Velocity control was dropped on 2026-12-23. The question is which method works under which condition, not whether one method wins overall.
Design: `docs/BENCHMARK_PLAN.md`. Unattended runs and decision rules: `docs/RUN_PROMPT.md`.
Current state and next step: `HANDOFF.md`.

## Where things run

- **All simulation, training and tests run on the lab PC, inside Docker only.** This
  laptop holds the synced copy of the code and the pulled results.
- If the lab is unreachable, stop and ask the user to run `connect-lab --tunnel-only`
  (it needs their sudo). Do not substitute local work.
- **Never change the lab PC itself:** no system packages, global environment, shell
  profile, variables, services or Docker settings. Run code only in containers; on the
  host use only file sync, status checks and `docker` commands. Driver files are mounted
  read-only.
- **Disk:** always report free space on the lab PC to the user, and stop if it is low.
  `scripts/docker_run.sh` refuses to start below 25 GB free. Never delete other
  projects' files or images to make room; ask.
- Lab copy: `~/mc-nav`. Raw frames stay there.

## Commands

    scripts/lab_sync.sh push                    # laptop -> lab (code only, deletes nothing)
    scripts/lab_sync.sh pull                    # lab results and maps -> laptop
    scripts/lab_sync.sh watch                   # copy GIFs, plots and logs every minute (light: once)
    scripts/status.sh                           # progress, lab use and free disk
    # on the lab, from ~/mc-nav; "python" in the container is Isaac Sim's
    scripts/run_group.sh single 0               # train seed 0 + evaluate + GIFs + plots, detached
    UPDATES=100 RESULTS=results/check scripts/run_group.sh dnav 0   # small check, own folder
    STOP=500 RESULTS=results/pilot scripts/run_group.sh single 0   # pilot on the full curriculum
    REWARD_PRESET=agile STOP=500 scripts/run_group.sh mc_sum 0     # deadline and motion-cost pilot
    LR=2e-4 STOP=1000 RESULTS=results/lr_2e-4 scripts/run_group.sh single 0   # other settings
    docker stop mcnav-dnav_s0                   # stop one; run_group.sh again resumes it
    scripts/docker_run.sh python -m pytest -q -p no:cacheprovider src/tests
    scripts/docker_run.sh python -m src.learn.train --method single --seed 0
    scripts/docker_run.sh python -m src.tests.evaluate results/dnav_s0 --split dev
    scripts/docker_run.sh python -m src.draw.plot                    # results/plots/
    scripts/docker_run.sh python -m src.draw.chase_gif TRACK.npz OUT.gif
    scripts/docker_run.sh python -m src.tests.smoke_methods           # every method, toy world, CPU
    scripts/docker_run.sh python -m src.env.make_maps --split train dev test   # missing maps only
    scripts/docker_run.sh python -m src.env.make_maps --engines gazebo isaac   # ten viewable maps
    RENDER=1 scripts/docker_run.sh python -m src.draw.render_isaac_maps
    scripts/docker_run.sh python -m src.tests.eval_dnav --scene medium --maps 0 1 --out results/X.json
    scripts/view_level.sh NAME                  # laptop: view a map in Gazebo

## Layout

Folder rules: `scripts/` holds only `.sh` files. Python lives in a subfolder of `src/` and runs from
the project root as `python -m src.FOLDER.NAME`. Tests and evaluation go in `src/tests/`. Throwaway
agent code goes in `temp/` (not in Git, but synced to the lab so it can run there).

- `config.py`: task and reward, PPO, every method (`METHODS`), maps, splits, curriculum
- `src/env/`: `nav_env.py` episodes; `cube_world.py` all maps as batched tensors (motion, routes,
  lidar, clearance); `rays.py` Warp kernels for lidar and box distances; `isaac_drones.py` PhysX
  bodies; `hummingbird.py` controller; `acro.py` commands, body shape, observation and reward;
  `make_maps.py` writes the benchmark's maps
- `src/learn/`: `ppo.py` the one learner and rollout loop; `aggregators.py` TorchJD wrappers;
  `train.py`
- `src/dnav/`: `dnav_paper.py` D-NAV lidar observation and encoder, adapted to the cubes;
  `dnav_world.py`, `dnav_policy.py` the released checkpoint in its own flat arena, for reference only
- `src/draw/`: `chase_gif.py` camera behind the UAV, drawn by ray casting (no Isaac renderer);
  `topdown_gif.py`; `plot.py`; `render_isaac_maps.py`
- `src/maps/`: self-contained map generator with Gazebo and Isaac writers; saved maps in `maps/`
- `src/tests/`: `test_*.py`; `evaluate.py` flies trained checkpoints; `eval_dnav.py` flies the released
  one; `status.py` prints progress; `smoke_methods.py`; `toy_nav.py`, `free_drones.py` worlds without Isaac, never a source of
  results
- `external/`: read-only references (not in Git). `papers/`: literature

## Training setup

- Maps: 10 densities (0.9% to 3.6%), per density 8 training, 2 development and 4 test maps.
  Do not open the test maps before the methods are final.
- Curriculum: sparse to dense over the first 75% of updates, 20% of resets on sparser maps, then
  all densities equally. It is the same for every method.
- 5,000 updates of 256 drones x 32 steps = 41 M steps (user's choice): 375 per density, then
  1,250 on all.
- Checkpoints every 250 updates: `last.pt` (full state) and `iter_N.pt`, which is evaluated, drawn
  (one GIF of a random route, the same for every method at that update) and added to `results/plots/`.
- Flight GIFs always play in real time at 10 fps, however long the flight (user's choice). A 20 s
  timeout is 200 frames. Throttle in the header is the mean rotor speed share (hover 54%).
- Plots: `METHOD_{performance,losses,heldout,motion,heldout_motion}.png` with one line per seed
  and one loss panel per critic. Comparison plots aggregate seeds. Motion plots show jerk,
  clearance, low-speed time, near-180° inversion, and powered descent when those fields are
  available. The log has a row every 10 updates.

## Task (`TaskConfig`, body-rate control is the user's choice, 2026-12-23)

- The policy commands collective thrust and three body rates at 50 Hz; `RateHummingbird` and PhysX
  run at 200 Hz. The middle of the action range hovers. No attitude or velocity controller helps.
- Limits: 10 rad/s roll and pitch, 3 rad/s yaw, lidar 10 m, 20 s. Speed and tilt have none.
- Reward: `docs/REWARD_DESIGN.md`. Arrival ends the episode. `legacy` is the benchmark default.
  The opt-in `agile` preset adds the terminal deadline and a bounded measured jerk cost.
- A powered descent means rotating through 180° to point body +z down before applying thrust.
  Count near-180° time from 170° and report powered time, clearance, and outcome together.
- The body is a flat disc (0.27 m radius, 0.12 m thick), so tilt changes what it fits through.
  `clearance_m` is from its surface.
- The maps must not change (user's choice). Every gap is at least 1 m wide, so none
  forces a roll; read `max_tilt_deg` and `max_spin_rps` before calling a policy acrobatic.
- No air drag, motor noise or sensor delay, so it says nothing yet about real flight.

## Constraints

- Methods differ only through `MethodConfig`. Shared settings, network sizes, seeds and
  environment stay identical, so a difference can be attributed to the method.
- The environment returns the reward channels in `config.CHANNELS` order, unsummed.
- Actor and critics share no weights, so critic structure reaches the actor only through
  advantages. Only the reference method `dnav` shares its encoder, as D-NAV does.
- Videos are GIFs merged from top-down PNG frames, not mp4.

## Gotchas

- **Docker GPU:** the lab has no NVIDIA Container Toolkit, so `--gpus all` fails.
  `docker_run.sh` passes devices and driver files directly (verified 2026-12-23).
- **Simulator:** the existing `jackal-sim:jazzy-isaac6` image (Isaac Sim 6.0, Python 3.12);
  no Isaac Lab, no new image. Extra packages live in `.cache/py`. Isaac runs only the drone
  physics (CPU); lidar, obstacle motion and collisions are torch on the GPU.
- **PhysX speed:** `src/env/isaac_drones.py` steps PhysX directly with USD write-back off. `World.step`
  and `RigidPrim` reads made a step 2 to 3 times slower.
- **Rotor lag:** D-NAV's 0.43 per 0.05 s step makes the rotors three times slower than in
  OmniDrones (0.016 s). The released checkpoint needs that; the task uses OmniDrones' 0.028 s.
- **PhysX overhead:** a step costs about 5 ms for 128 or 256 drones, so training flies 256.
- **Lidar speed:** `src/env/rays.py` tests the nearest boxes first and stops at the first certain hit.
  Import it only after Isaac has started, since Isaac brings its own Warp.
- **PhysX threads:** `THREADS = 2` in `src/env/isaac_drones.py`. With Isaac's default of 32, idle
  threads used up the 8 CPUs of `run_group.sh` and a control step took 22.6 ms instead of 4.5. One
  thread hangs. Do not raise it without measuring.
- **No `torch.compile` (tested 2026-12-24, PyTorch 2.10):** it was a third faster but wrong. The
  lidar features differed on real flights, and about 1 in 20 fresh starts gave NaN gradients in the
  first step. Synthetic checks did not show the first problem; compare recorded flights.
- **Recorded learning step:** `_backward` and `_descend` are two CUDA graphs for every method; a
  gradient combiner runs between them, partly on the CPU. Minibatches must all have the same size.
- **Recording needs a free graph:** anything from an eager step that keeps its autograd graph alive can make
  `_record` fail (`mc_cagrad`, 2026-12-26). `_backward` returns its log detached; keep it so.
- **Speed:** (2026-12-24, one run, sparse maps, no evaluator) `single` takes 1.3 s per update and
  `mc_pcgrad` 2.4 s. Half of `single` is learning: 128 small steps per update.
- **Pilots:** `--updates` stretches the curriculum, so a short run meets dense maps early. Use `--stop`.
- **Value loss differs from D-NAV's code on purpose:** the clipping reference is converted to the updated
  return normalization, and the larger loss is chosen per sample, not after averaging.
- **D-NAV does not run as released:** its Isaac Sim 2023.1.0 image is no longer on NGC.
  Ours is a port (`src/tests/eval_dnav.py`).
- **Collisions:** the body disc touches a block or a side of the closed room, also checked halfway
  between control steps. Outcomes say what was hit (`hit_static`, `hit_moving`, `hit_room`).
- **Two agents:** the maps were changed by another session while this one was editing. Check
  `HANDOFF.md` and file times first.
- `external/mcrl` is the earlier 2-D multi-critic TD3 study; read its `CLAUDE.md` before
  claiming anything about multi-critic novelty.
