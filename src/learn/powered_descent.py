"""Qualify and imitate powered descents in Isaac on training-map corridors."""

import argparse
import json
from pathlib import Path

import numpy as np


def corridors(maps, count, seed):
    """Sample vertical corridors clear of swept obstacles, including recovery space."""
    rng = np.random.default_rng(seed)
    routes = []
    for _ in range(count * 800):
        i = int(rng.integers(len(maps)))
        room = maps[i]
        low, high = room.dynamic.swept()
        low = np.vstack((low, room.static_center - room.static_size / 2))
        high = np.vstack((high, room.static_center + room.static_size / 2))
        xy = rng.uniform(-room.size_m[:2] / 2 + 2, room.size_m[:2] / 2 - 2)
        drop = rng.uniform(8, 16)
        z = rng.uniform(4, room.size_m[2] - drop - 2)
        start, goal = [*xy, z + drop], [*xy, z]
        lower, upper = np.array(goal) - [1.5, 1.5, 2], np.array(start) + [1.5, 1.5, 1]
        if not ((low <= upper) & (high >= lower)).all(axis=1).any():
            routes.append((i, start, goal, rng.uniform(0, room.loop_s)))
            if len(routes) == count:
                return routes
    raise ValueError(f"Only found {len(routes)} clear descent corridors")


def run(args):
    import torch

    import config
    from src.dnav.dnav_paper import Encoder
    from src.dnav.dnav_world import quat_to_matrix
    from src.env.cube_world import CubeWorld, load_maps
    from src.env.hummingbird import GRAVITY, HOVER_FRACTION
    from src.env.isaac_drones import IsaacDrones
    from src.env.nav_env import GOAL, HIT, NavEnv
    from src.learn.ppo import PPO

    device = 'cuda:0'
    task = config.TASK_PRESETS['agile']
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    count = 128
    drones = IsaacDrones(count, device)
    learner = PPO(lambda width: Encoder(task, width), 4, config.METHODS['mc_sum'], device=device)
    model = torch.load(args.checkpoint, map_location=device, weights_only=True)['learner']['model']
    learner.load_state_dict(model)
    metrics = {}

    def make_env(split, seed):
        _, maps = load_maps(split)
        rows = corridors(maps, count, seed)
        columns = [torch.as_tensor(np.asarray(c), device=device) for c in zip(*rows)]
        return NavEnv(CubeWorld(maps, count, device), drones, task, seed), [
            columns[0], *(x.float() for x in columns[1:])
        ]

    def fly(env, route, mode, collect=False):
        """Collect matching policy observations and keep scoring after first entry."""
        map_id, start, goal, phase = route
        env.begin(env.ids, map_id, start, goal, phase)
        obs = env.observe(env.ids)
        elapsed = torch.full((count,), torch.inf, device=device)
        pulse = torch.full((count,), -1.0, device=device)
        records = []
        collided = torch.zeros(count, dtype=torch.bool, device=device)
        # Sweep pulse lengths in the teacher batch without tuning on development.
        pulse_s = torch.linspace(.18, .34, count, device=device)
        for tick in range(250):
            pos, quat, vel, _ = drones.state
            rot = quat_to_matrix(quat)
            if mode == 'policy':
                with torch.no_grad():
                    action, _ = learner.act(obs, is_greedy=True)
            else:
                offset = goal - pos
                desired_vz = (2.5 * offset[:, 2]).clamp(-16, 5)
                accel = torch.cat([3 * offset[:, :2] - 2.5 * vel[:, :2],
                                   (4 * (desired_vz - vel[:, 2]) + GRAVITY)[:, None]], 1)
                accel[:, 2].clamp_(min=0.05)
                axis = rot[:, :, 2]
                target = torch.nn.functional.normalize(accel, dim=1)
                omega = (rot.mT @ torch.linalg.cross(axis, target).unsqueeze(-1)).squeeze(-1) * 8
                fraction = ((accel * axis).sum(1) * (HOVER_FRACTION / GRAVITY)).clamp(0, 1)
                if mode in ('flip', 'aggregate'):
                    roll = torch.atan2(rot[:, 2, 1], rot[:, 2, 2])
                    started = (pulse < 0) & (axis[:, 2] <= -0.9848)
                    pulse = torch.where(started, tick * task.dt_s, pulse)
                    turning = pulse < 0
                    powered = ~turning & (tick * task.dt_s < pulse + pulse_s)
                    recovery = ~turning & ~powered & (axis[:, 2] < .90)
                    rate = (8 * (torch.pi - roll.abs())).clamp(0, 10)
                    # Keep turning in the initial direction after crossing 180 degrees.
                    rate = torch.where(turning, rate, (-8 * torch.sin(roll / 2)).clamp(-10, 10))
                    rate = torch.where(powered, 8 * torch.atan2(torch.sin(torch.pi-roll),
                                                               torch.cos(torch.pi-roll)), rate)
                    maneuver = turning | powered | recovery
                    omega[maneuver] = 0
                    omega[maneuver, 0] = rate[maneuver]
                    fraction = torch.where(maneuver, torch.where(powered, .85, .06), fraction)
                thrust = torch.where(fraction < HOVER_FRACTION,
                                     .5 * fraction / HOVER_FRACTION,
                                     .5 + .5 * (fraction-HOVER_FRACTION) / (1-HOVER_FRACTION))
                rates = torch.tensor(task.max_rates_rps, device=device)
                action = torch.cat([thrust[:, None], .5 + .5 * omega / rates], 1).clamp(.001, .999)
            if collect:
                records.append((obs, action))
            if mode == 'aggregate':
                with torch.no_grad():
                    student, _ = learner.act(obs, is_greedy=True)
                    action = .75 * action + .25 * student
            obs, _, outcome = env.advance(action)
            elapsed = torch.where((outcome == GOAL) & ~collided & elapsed.isinf(),
                                  (tick+1) * task.dt_s, elapsed)
            collided |= outcome >= HIT
        pos, quat, vel, _ = drones.state
        settled = ((pos-goal).norm(dim=1) < .75) & (vel.norm(dim=1) < 1)
        upright = quat_to_matrix(quat)[:, 2, 2] > .90
        safe = ~collided & settled & upright & elapsed.isfinite() & (env.clearance_m > .12)
        powered = env.powered_dive_s >= .10
        mean_time = elapsed[safe].median().item() if safe.any() else None
        metrics[f'{mode}_{len(metrics)}'] = dict(
            flights=count, arrived=int(elapsed.isfinite().sum()), collisions=int(collided.sum()),
            inverted=int((env.max_tilt_deg >= 170).sum()), powered=int(powered.sum()),
            recovered=int(safe.sum()), powered_recoveries=int((safe & powered).sum()),
            median_recovered_arrival_s=mean_time)
        print(metrics, flush=True)
        return elapsed, safe, powered, records

    train, routes = make_env('train', args.seed)
    control_time, control_safe, _, _ = fly(train, routes, 'upright')
    flip_time, flip_safe, inverted, records = fly(train, routes, 'flip', collect=True)
    valid = flip_safe & inverted
    metrics['faster_than_recovered_upright'] = int((valid & control_safe
                                                    & (flip_time < control_time)).sum())
    metrics['accepted_training_demos'] = int(valid.sum())
    print('Accepted recovered powered demonstrations:', int(valid.sum()), flush=True)
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    if not valid.any():
        raise RuntimeError('Teacher did not produce a qualified powered descent')

    # Retain original policy actions as anchors on standard training-map routes.
    train.reset(train.ids)
    anchor = train.observe(train.ids)
    anchors = []
    with torch.no_grad():
        for _ in range(64):
            action, _ = learner.act(anchor, is_greedy=True)
            anchors.append((anchor, action))
            anchor = train.step(action).obs

    def dataset(examples, masks):
        data = {k: torch.cat([o[k][mask] for (o, _), mask in zip(examples, masks)])
                for k in examples[0][0]}
        return data, torch.cat([a[mask] for (_, a), mask in zip(examples, masks)])

    # Keep maneuver and braking data, without letting the final hover dominate.
    masks = [valid & (tick * task.dt_s <= flip_time + .6) for tick in range(len(records))]
    demo = dataset(records, masks)
    focused = dataset(records[:65], masks[:65]) if args.focus else demo
    regular = dataset(anchors, [slice(None)] * len(anchors))
    optim = torch.optim.Adam(learner.actor_params, lr=2e-4)
    dev, dev_routes = make_env('dev', args.seed+1000)
    fly(dev, dev_routes, 'policy')
    for step in range(args.steps):
        if args.aggregate and step in (args.steps // 3, 2 * args.steps // 3):
            drones.configure(task)
            times, safe, powered, visited = fly(train, routes, 'aggregate', collect=True)
            valid_visited = safe & powered
            if valid_visited.any():
                masks = [valid_visited & (i * task.dt_s <= times + .6)
                         for i in range(len(visited))]
                extra_obs, extra_action = dataset(visited, masks)
                demo = ({k: torch.cat((v, extra_obs[k])) for k, v in demo[0].items()},
                        torch.cat((demo[1], extra_action)))
            del visited
            (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2))
        batch = []
        for obs, action in (demo, regular, focused):
            ids = torch.randint(len(action), (256,), device=device)
            batch.append((learner.policy({k: v[ids] for k,v in obs.items()}).mean, action[ids]))
        loss = torch.nn.functional.smooth_l1_loss(*batch[0], beta=.15)
        loss += (0.25 if args.focus else 1.) * torch.nn.functional.smooth_l1_loss(
            *batch[1], beta=.15)
        if args.focus:
            loss += torch.nn.functional.smooth_l1_loss(*batch[2], beta=.15)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learner.actor_params, 1)
        optim.step()
        if (step + 1) % 250 == 0 or step + 1 == args.steps:
            print('IMITATION', step+1, float(loss.detach()), flush=True)
    torch.save({'update': int(args.steps), 'learner': learner.checkpoint()}, args.out/'maneuver.pt')
    fly(dev, dev_routes, 'policy')
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--focus', action='store_true', help='emphasize flip, pulse and recovery')
    parser.add_argument('--aggregate', action='store_true', help='label student-perturbed flights')
    run(parser.parse_args())


if __name__ == '__main__':
    from src.env.isaac_drones import run_and_exit
    run_and_exit(main)
