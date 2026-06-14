"""
Unit tests for the LBM feature set: derived fields, Guo forcing, Smagorinsky
LES, checkpointing, history recording, and the headless CLI.

Run with:  pytest test_features.py
"""
import os
import warnings

import numpy as np
import pytest

from fluid_sim import LBMSimulation
from fluid_sim.core import LatticeConstants


@pytest.fixture
def cylinder():
    warnings.simplefilter("ignore", RuntimeWarning)
    sim = LBMSimulation(60, 30, reynolds=100, flow_speed=0.05)
    sim.setup_cylinder_obstacle(15, 15, 5)
    return sim


# ----------------------------------------------------------------------
# Derived fields
# ----------------------------------------------------------------------
def test_vorticity_shape_and_zero_for_uniform_flow():
    sim = LBMSimulation(20, 20, reynolds=50, flow_speed=0.05)
    sim.setup_cylinder_obstacle(10, 10, 3)
    # A uniform field has zero vorticity.
    sim.u = np.zeros((2, sim.nx, sim.ny))
    sim.u[0] = 0.1
    w = sim.get_vorticity()
    assert w.shape == (sim.nx, sim.ny)
    assert np.allclose(w, 0.0, atol=1e-12)


def test_stream_function_recovers_ux():
    """For a unidirectional shear u_x=f(y), v=0, dpsi/dy must equal u_x."""
    sim = LBMSimulation(16, 32, reynolds=50, flow_speed=0.05)
    sim.setup_channel()
    y = np.arange(sim.ny)
    profile = 0.01 * (y / sim.ny) * (1 - y / sim.ny)
    sim.u = np.zeros((2, sim.nx, sim.ny))
    sim.u[0] = profile[None, :]
    psi = sim.get_stream_function()
    dpsi_dy = np.gradient(psi, axis=1)
    # Interior agreement (skip the one-sided boundary rows).
    assert np.allclose(dpsi_dy[:, 1:-1], sim.u[0][:, 1:-1], atol=1e-3)


# ----------------------------------------------------------------------
# Body force (Guo)
# ----------------------------------------------------------------------
def test_body_force_drives_flow_from_rest():
    sim = LBMSimulation(20, 30, reynolds=50, flow_speed=0.0,
                        omega=1.0, wall_mode="noslip")
    sim.setup_channel()
    assert sim.get_velocity_magnitude().max() == pytest.approx(0.0, abs=1e-9)
    sim.set_body_force(1e-5, 0.0)
    for _ in range(60):
        sim.step()
    # The constant force must accelerate the fluid in +x.
    assert sim.get_velocity_magnitude().max() > 1e-5
    assert sim.u[0].mean() > 0.0


def test_zero_body_force_is_noop():
    a = LBMSimulation(30, 20, reynolds=80, flow_speed=0.05, omega=1.2)
    a.setup_cylinder_obstacle(8, 10, 3)
    b = LBMSimulation(30, 20, reynolds=80, flow_speed=0.05, omega=1.2)
    b.setup_cylinder_obstacle(8, 10, 3)
    b.set_body_force(0.0, 0.0)
    for _ in range(20):
        a.step()
        b.step()
    assert np.allclose(a.fin, b.fin)


# ----------------------------------------------------------------------
# Smagorinsky LES
# ----------------------------------------------------------------------
def test_les_runs_and_stays_finite():
    sim = LBMSimulation(50, 30, reynolds=3000, flow_speed=0.1)
    sim.setup_cylinder_obstacle(12, 15, 5)
    sim.enable_les(0.16)
    for _ in range(40):
        d = sim.step()
    assert np.all(np.isfinite(sim.fin))
    assert np.isfinite(d["max_velocity"])


def test_les_increases_effective_dissipation():
    """LES eddy viscosity should never relax faster than base BGK omega."""
    sim = LBMSimulation(40, 30, reynolds=2000, flow_speed=0.1, omega=1.8)
    sim.setup_cylinder_obstacle(10, 15, 4)
    sim.enable_les(0.18)
    for _ in range(10):
        sim.step()
    rho = LatticeConstants.compute_density(sim.fin)
    feq = sim.lattice.equilibrium_distribution(sim.nx, sim.ny, rho, sim.u)
    omega_eff = sim._effective_omega(sim.fin, feq, np.maximum(rho, 1e-8))
    # eddy viscosity adds to nu => tau grows => omega_eff <= omega everywhere.
    assert np.all(omega_eff <= sim.omega + 1e-9)


def test_enable_les_rejects_negative():
    sim = LBMSimulation(20, 20, reynolds=50, flow_speed=0.05)
    sim.setup_cylinder_obstacle(10, 10, 3)
    with pytest.raises(ValueError):
        sim.enable_les(-0.1)


# ----------------------------------------------------------------------
# Checkpointing
# ----------------------------------------------------------------------
def test_checkpoint_round_trip(cylinder, tmp_path):
    for _ in range(15):
        cylinder.step()
    path = str(tmp_path / "ckpt.npz")
    cylinder.save_checkpoint(path)

    restored = LBMSimulation(60, 30, reynolds=100, flow_speed=0.05)
    restored.setup_cylinder_obstacle(15, 15, 5)
    restored.load_checkpoint(path)

    assert restored.time_step == cylinder.time_step
    assert np.allclose(restored.fin, cylinder.fin)
    assert np.array_equal(restored.obstacle, cylinder.obstacle)

    # Continuing from a checkpoint must match an uninterrupted run.
    cont = LBMSimulation(60, 30, reynolds=100, flow_speed=0.05)
    cont.setup_cylinder_obstacle(15, 15, 5)
    for _ in range(20):
        cont.step()
    for _ in range(5):
        restored.step()
        cylinder.step()
    assert np.allclose(restored.fin, cont.fin)


# ----------------------------------------------------------------------
# History & probes
# ----------------------------------------------------------------------
def test_history_and_probes(cylinder, tmp_path):
    cylinder.record_history = True
    cylinder.add_probe("wake", 30, 15)
    for _ in range(12):
        cylinder.step()
    assert len(cylinder.history) == 12
    assert "u_wake" in cylinder.history[-1]
    assert cylinder.history[-1]["time_step"] == 12

    csv_path = str(tmp_path / "hist.csv")
    cylinder.export_history_csv(csv_path)
    assert os.path.exists(csv_path)
    with open(csv_path) as f:
        lines = f.read().splitlines()
    assert len(lines) == 13  # header + 12 rows


def test_add_probe_out_of_bounds(cylinder):
    with pytest.raises(ValueError):
        cylinder.add_probe("bad", 999, 0)


def test_export_history_without_recording_raises(cylinder, tmp_path):
    with pytest.raises(RuntimeError):
        cylinder.export_history_csv(str(tmp_path / "x.csv"))


# ----------------------------------------------------------------------
# Body force injects streamwise momentum
# ----------------------------------------------------------------------
def test_body_force_injects_streamwise_momentum():
    """A +x body force must raise total streamwise momentum vs. the unforced run.

    (The solver imposes a Zou/He inlet and a Neumann outlet, so x is never
    periodic and total mass is not a conserved invariant; momentum injection
    is the meaningful physical check here.)"""
    def total_px(force):
        sim = LBMSimulation(24, 24, reynolds=50, flow_speed=0.0,
                            omega=1.0, wall_mode="noslip")
        sim.setup_channel()
        sim.set_body_force(force, 0.0)
        for _ in range(40):
            sim.step()
        return float((LatticeConstants.compute_density(sim.fin) * sim.u[0]).sum())

    assert total_px(1e-5) > total_px(0.0) + 1e-9


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def test_cli_runs_headless(tmp_path):
    from fluid_sim.cli import main
    csv_path = str(tmp_path / "h.csv")
    ckpt = str(tmp_path / "c.npz")
    rc = main([
        "--case", "cylinder", "--nx", "40", "--ny", "24",
        "--steps", "20", "--interval", "20", "--quiet",
        "--history-csv", csv_path, "--checkpoint", ckpt,
    ])
    assert rc == 0
    assert os.path.exists(csv_path)
    assert os.path.exists(ckpt)
