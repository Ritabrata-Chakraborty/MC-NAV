"""Paired agile-flight plots and diagnostics from 50 Hz evaluation traces."""

from pathlib import Path

import numpy as np

from src.draw.plot import COLORS, make_figure, save

MOTION_FIELDS = ("goal_m", "clearance_m", "speed_mps", "vz_mps", "az_mps2", "tilt_deg",
                 "requested_thrust", "applied_thrust", "jerk_mps3", "rate_error_rps",
                 "max_rotor_speed", "altitude_m")


def summarize_motion(trace: np.ndarray, steps: int, dt_s: float, hit_after_goal: bool) -> dict:
    """Flight metrics end at the scored event. The optional continuation measures recovery."""
    s = dict(zip(MOTION_FIELDS, trace.T))
    clearance = s["clearance_m"][:steps]
    jerk = s["jerk_mps3"][1:steps]  # differencing needs two acceleration samples
    powered = (s["tilt_deg"] >= 170) & (s["vz_mps"] < 0) & (s["az_mps2"] < -11.81)
    inverted = np.flatnonzero(powered[:steps])
    recovery = np.empty(0, dtype=int)
    if len(inverted):
        ticks = np.arange(len(trace))
        recovery = np.flatnonzero((ticks > inverted[-1]) & (s["tilt_deg"] <= 45)
                                  & (s["vz_mps"] >= -0.5))
    recovered_at = int(recovery[0]) if len(recovery) and not hit_after_goal else None
    return {
        "final_goal_m": float(s["goal_m"][steps - 1]),
        "jerk_p95_mps3": float(np.percentile(jerk, 95)) if len(jerk) else None,
        "clearance_p05_m": float(np.percentile(clearance, 5)),
        "clearance_under_010_share": float((clearance < 0.10).mean()),
        "clearance_under_030_share": float((clearance < 0.30).mean()),
        "clearance_under_065_share": float((clearance < 0.65).mean()),
        "mean_rate_error_rps": float(s["rate_error_rps"][:steps].mean()),
        "rotor_saturation_share": float((s["max_rotor_speed"][:steps] >= 0.99).mean()),
        "recovered_powered_descent": recovered_at is not None and len(inverted) * dt_s >= 0.1,
        "recovery_clearance_m": None if recovered_at is None else
        float(s["clearance_m"][recovered_at]),
        "recovery_altitude_m": None if recovered_at is None else
        float(s["altitude_m"][recovered_at]),
        "post_arrival_collision": bool(hit_after_goal),
        "diagnostic_steps": len(trace),
    }


def trace_routes(flights: list[dict], fallback: int) -> list[int]:
    """Choose reproducible contrasting cases. Use the same rows for the legacy plot."""
    selected = [
        next((i for i, f in enumerate(flights)
              if f["outcome"] == "success" and f["climb_m"] <= -5), None),
        next((i for i, f in enumerate(flights)
              if f["outcome"].startswith("hit_") and f["time_s"] <= 2), None),
        next((i for i, f in enumerate(flights) if f["outcome"] == "timeout"
              and f["straight_m"] - f["closest_goal_m"] < 1), None),
        next((i for i, f in enumerate(flights)
              if f["outcome"] == "success" and f["clearance_m"] < 0.45), None),
        fallback,
    ]
    return list(dict.fromkeys(i for i in selected if i is not None))


def plot_trace(motion: np.ndarray, flights: list[dict], shown: list[int], dt_s: float,
               path: Path) -> None:
    panels = {
        "goal_m": "Distance to Goal (m)", "clearance_m": "Surface Clearance (m)",
        "speed_mps": "Speed (m/s)", "vz_mps": "Vertical Velocity (m/s)",
        "az_mps2": "Vertical Acceleration (m/s²)", "tilt_deg": "Tilt (deg)",
        "requested_thrust": "Commanded Collective Thrust",
        "applied_thrust": "Applied Collective Thrust",
        "jerk_mps3": "Translational Jerk (m/s³)", "rate_error_rps": "Rate Error (rad/s)",
        "max_rotor_speed": "Maximum Rotor Speed Fraction", "altitude_m": "Altitude (m)",
    }
    fig, axes = make_figure("Paired Flight Traces", [(name, "Time (s)") for name in panels.values()])
    for n, i in enumerate(shown):
        flight = flights[i]
        label = f"Route {i} · {flight['outcome'].replace('_', ' ').title()}"
        count = round(flight["time_s"] / dt_s)
        trace = dict(zip(MOTION_FIELDS, motion[:flight["diagnostic_steps"], i].T))
        for ax, key in zip(axes, panels):
            values = trace[key]
            time_s = (np.arange(len(values)) + 1) * dt_s
            ax.plot(time_s[:count], values[:count], color=COLORS[n], label=label)
            if len(values) > count:
                ax.plot(time_s[count - 1:], values[count - 1:], color=COLORS[n], linestyle="--")
    save(fig, axes, path)


def plot_comparison(legacy: list[dict], agile: list[dict], path: Path) -> None:
    """Compare matched development routes and show jerk even on failed flights."""
    route_keys = ("route_id", "map", "start_m", "goal_m", "obstacle_phase_s")
    legacy_routes = [tuple(f[key] for key in route_keys) for f in legacy]
    agile_routes = [tuple(f[key] for key in route_keys) for f in agile]
    if legacy_routes != agile_routes:
        raise ValueError("Legacy and agile evaluation routes do not match")
    panels = [("Cumulative Arrival Rate", "Time (s)"),
              ("Collision and Timeout Rates", "Outcome"),
              ("RMS Jerk by Outcome (m/s³)", "Outcome"),
              ("95th Percentile Jerk by Outcome (m/s³)", "Outcome"),
              ("Time Near Obstacles", "Surface Clearance (m)"),
              ("Goal Progress and Loitering", "Measure"),
              ("Powered Descent and Recovery", "Measure"),
              ("Arrival Time on Paired Successes (s)", "Legacy Arrival Time (s)")]
    fig, axes = make_figure("Legacy and Agile Flight Comparison", panels)
    limits = 0.10, 0.30, 0.65
    outcomes = ("Success", "Collision", "Timeout")
    for n, (label, flights) in enumerate((("Legacy", legacy), ("Agile", agile))):
        color = COLORS[n]
        arrivals = sorted(f["time_s"] for f in flights if f["outcome"] == "success")
        axes[0].step([0, *arrivals, 20], np.r_[0, np.arange(1, len(arrivals) + 1), len(arrivals)]
                     / len(flights), where="post", label=label, color=color)
        by_outcome = [[f for f in flights if f["outcome"] == outcome.lower()
                       or outcome == "Collision" and f["outcome"].startswith("hit_")]
                      for outcome in outcomes]
        x = np.arange(3) + (n - 0.5) * 0.32
        early = sum(f["time_s"] <= 2 for f in by_outcome[1])
        axes[1].bar(x, [len(by_outcome[1])/len(flights), len(by_outcome[2])/len(flights),
                        early/len(flights)], width=0.30, color=color, label=label)
        axes[1].set_xticks(range(3), ("Collision", "Timeout", "Early Collision"))
        for ax, key in zip(axes[2:4], ("jerk_rms_mps3", "jerk_p95_mps3")):
            for i, rows in enumerate(by_outcome):
                values = [f[key] for f in rows if f.get(key) is not None]
                if values:
                    low, middle, high = np.percentile(values, [10, 50, 90])
                    ax.errorbar(x[i], middle, yerr=[[middle-low], [high-middle]], fmt="o",
                                color=color, label=label if i == 0 else None)
            ax.set_xticks(range(3), outcomes)
        axes[4].plot(limits, [np.mean([f[f"clearance_under_{round(c*100):03d}_share"]
                                      for f in flights]) for c in limits], "o-",
                     color=color, label=label)
        timeouts = by_outcome[2]
        if timeouts:
            progress = np.median([f["straight_m"] - f["closest_goal_m"] for f in timeouts])
            axes[5].bar(x[0], progress, width=0.30, color=color, label=label)
        axes[5].bar(x[1], np.median([f["open_low_speed_s"] for f in flights]),
                    width=0.30, color=color)
        axes[5].set_xticks(range(2), ("Timeout Progress (m)", "Open-Space Low Speed (s)"))
        down = [f for f in flights if f["climb_m"] <= -5]
        if down:
            powered = [f for f in down if f["powered_dive_s"] >= 0.0999]
            recovered = [f for f in powered if f["outcome"] == "success"
                         and f["recovered_powered_descent"]]
            axes[6].bar(x[:2], np.array([len(powered), len(recovered)])/len(down),
                        width=0.30, color=color, label=label)
            axes[6].set_xticks(range(2), ("Powered Descent", "Recovered Arrival"))
    paired = [(a["time_s"], b["time_s"]) for a, b in zip(legacy, agile)
              if a["outcome"] == b["outcome"] == "success"]
    axes[7].plot([0, 20], [0, 20], color="0.6", lw=1)
    if paired:
        axes[7].scatter(*zip(*paired), label=f"{len(paired)} Paired Arrivals", s=14)
    axes[7].set_ylabel("Agile Arrival Time (s)")
    save(fig, axes, path)
