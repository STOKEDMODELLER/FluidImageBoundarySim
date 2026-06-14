"""
Headless command-line runner for the LBM simulator.

Run a simulation without the GUI, optionally rendering snapshots and dumping
the diagnostics time-series — handy for batch jobs, CI, and reproducible runs.

Examples
--------
    python -m fluid_sim --case cylinder --steps 2000 --snapshots out/
    python -m fluid_sim --case channel --body-force 1e-5 --field vorticity
    python -m fluid_sim --case mask --mask bitmap666.png --les 0.16
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np

from .core import LBMSimulation

CASES = ("cylinder", "rectangle", "channel", "channel_cylinder", "mask")
FIELDS = ("velocity", "vorticity", "pressure", "stream")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fluid_sim",
        description="Headless D2Q9 BGK Lattice Boltzmann runner.",
    )
    p.add_argument("--case", choices=CASES, default="cylinder",
                   help="Flow configuration to run (default: cylinder).")
    p.add_argument("--nx", type=int, default=250, help="Grid cells in x.")
    p.add_argument("--ny", type=int, default=120, help="Grid cells in y.")
    p.add_argument("--reynolds", type=float, default=300.0, help="Target Reynolds number.")
    p.add_argument("--flow-speed", type=float, default=0.05, help="Inlet velocity (lattice units).")
    p.add_argument("--omega", type=float, default=None, help="Override BGK relaxation parameter.")
    p.add_argument("--steps", type=int, default=2000, help="Number of time steps.")
    p.add_argument("--radius", type=float, default=None, help="Obstacle radius (cylinder).")
    p.add_argument("--mask", type=str, default=None, help="PNG obstacle mask (case=mask).")
    p.add_argument("--mask-scale", type=float, default=1.0, help="Scale factor for the mask image.")
    p.add_argument("--ramp", type=int, default=0, help="Inlet ramp steps (0 = impulsive start).")
    p.add_argument("--sponge", type=int, default=0, help="Inlet/outlet sponge width in cells.")
    p.add_argument("--sponge-strength", type=float, default=0.0, help="Sponge relaxation strength.")
    p.add_argument("--body-force", type=float, default=0.0, help="Constant streamwise body force (Guo).")
    p.add_argument("--les", type=float, default=0.0, help="Smagorinsky constant (0 disables LES).")
    p.add_argument("--snapshots", type=str, default=None, help="Directory for PNG snapshots.")
    p.add_argument("--field", choices=FIELDS, default="velocity", help="Field to render.")
    p.add_argument("--interval", type=int, default=100, help="Steps between snapshots / log lines.")
    p.add_argument("--history-csv", type=str, default=None, help="Write diagnostics history to CSV.")
    p.add_argument("--checkpoint", type=str, default=None, help="Write final state to this .npz.")
    p.add_argument("--quiet", action="store_true", help="Suppress per-interval log lines.")
    return p


def _setup_case(sim: LBMSimulation, args: argparse.Namespace) -> None:
    cx, cy = args.nx / 4.0, args.ny / 2.0
    r = args.radius if args.radius is not None else args.ny / 9.0
    if args.case == "cylinder":
        sim.setup_cylinder_obstacle(cx, cy, r)
    elif args.case == "rectangle":
        sim.setup_rectangle_obstacle(cx, cy, 2 * r, r)
    elif args.case == "channel":
        sim.setup_channel()
    elif args.case == "channel_cylinder":
        sim.setup_channel_with_cylinder(cx, cy, r)
    elif args.case == "mask":
        if not args.mask:
            raise SystemExit("--case mask requires --mask <file.png>")
        sim.setup_from_mask(args.mask, args.mask_scale)


def _field_array(sim: LBMSimulation, field: str) -> np.ndarray:
    if field == "velocity":
        return sim.get_velocity_magnitude()
    if field == "vorticity":
        return sim.get_vorticity()
    if field == "pressure":
        return sim.get_pressure_fluctuation()
    if field == "stream":
        return sim.get_stream_function()
    raise ValueError(field)


def _save_snapshot(sim: LBMSimulation, field: str, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = _field_array(sim, field).T  # (ny, nx) for imshow
    cmap = "RdBu_r" if field in ("vorticity", "pressure") else "viridis"
    fig, ax = plt.subplots(figsize=(8, 8 * sim.ny / max(sim.nx, 1)))
    im = ax.imshow(data, origin="lower", cmap=cmap, aspect="equal")
    if sim.obstacle is not None:
        ax.imshow(np.ma.masked_where(~sim.obstacle.T, sim.obstacle.T),
                  origin="lower", cmap="gray_r", alpha=0.6, aspect="equal")
    ax.set_title(f"{field} @ step {sim.time_step}")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> int:
    sim = LBMSimulation(args.nx, args.ny, reynolds=args.reynolds,
                        flow_speed=args.flow_speed, omega=args.omega)
    _setup_case(sim, args)

    sim.ramp_steps = max(0, args.ramp)
    if args.sponge > 0 and args.sponge_strength > 0:
        sim.sponge_inlet_width = args.sponge
        sim.sponge_outlet_width = args.sponge
        sim.sponge_strength = args.sponge_strength
    if args.body_force != 0.0:
        sim.set_body_force(args.body_force, 0.0)
    if args.les > 0.0:
        sim.enable_les(args.les)

    if args.history_csv:
        sim.record_history = True

    if args.snapshots:
        os.makedirs(args.snapshots, exist_ok=True)

    last = {}
    for step in range(1, args.steps + 1):
        last = sim.step()
        if step % args.interval == 0 or step == args.steps:
            if not args.quiet:
                print(f"step {step:6d}  max|u|={last['max_velocity']:.4f}  "
                      f"Ma={last['mach_number']:.3f}  Re={last['reynolds_realised']:.1f}  "
                      f"Cd={last['Cd']:.3f}  Cl={last['Cl']:.3f}  "
                      f"stable={last['is_stable']}")
            if args.snapshots:
                fname = os.path.join(args.snapshots, f"{args.field}_{step:06d}.png")
                _save_snapshot(sim, args.field, fname)

    if args.history_csv:
        sim.export_history_csv(args.history_csv)
        print(f"history written to {args.history_csv}")
    if args.checkpoint:
        sim.save_checkpoint(args.checkpoint)
        print(f"checkpoint written to {args.checkpoint}")

    if not last.get("is_stable", True):
        warnings.warn("Simulation finished in an unstable state (check Ma/omega).",
                      RuntimeWarning)
    return 0


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
