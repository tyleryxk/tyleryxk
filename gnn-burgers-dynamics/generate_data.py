"""Generate the original simulated Burgers observation dataset.

This is the reference-solver and data-generation portion of the original
V2 experiment. It does not train the earlier exploratory GNN.
"""
import argparse
from pathlib import Path

import numpy as np

SEED = 20261123
N = 64
NU = 0.15
L = 2 * np.pi
T_FINAL = 1.0
SIM_DT = 0.002
OBS_COUNT = 21
TRAIN_COUNT = 24
VAL_COUNT = 4
TEST_COUNT = 4
ROOT = Path(__file__).resolve().parent

DX = L / N

xx = np.arange(N) * DX
X, Y = np.meshgrid(xx, xx, indexing="ij")

num_internal_steps = round(T_FINAL / SIM_DT)

assert abs(
    num_internal_steps * SIM_DT - T_FINAL
) < 1e-12

assert num_internal_steps % (OBS_COUNT - 1) == 0

save_every = num_internal_steps // (OBS_COUNT - 1)

times = np.linspace(0, T_FINAL, OBS_COUNT)
obs_dt = float(times[1] - times[0])


def sample_initial(rng):

    u = np.zeros((N, N), dtype=np.float64)
    v = np.zeros((N, N), dtype=np.float64)

    for k in (1, 2):

        a, b, c, d = rng.uniform(
            -0.5, 0.5, size=4
        )

        u += (
            a * np.sin(k * X)
            + b * np.cos(k * Y)
        )

        v += (
            c * np.sin(k * Y)
            + d * np.cos(k * X)
        )

    return u, v


def upwind(field, velocity, axis):

    backward = (
        field - np.roll(field, 1, axis=axis)
    ) / DX

    forward = (
        np.roll(field, -1, axis=axis) - field
    ) / DX

    return np.where(
        velocity >= 0,
        backward,
        forward
    )


def laplacian(field):

    return (
        np.roll(field, 1, axis=0)
        + np.roll(field, -1, axis=0)
        + np.roll(field, 1, axis=1)
        + np.roll(field, -1, axis=1)
        - 4 * field
    ) / DX**2


def burgers_rhs(u, v):

    du = (
        -u * upwind(u, u, axis=0)
        -v * upwind(u, v, axis=1)
        + NU * laplacian(u)
    )

    dv = (
        -u * upwind(v, u, axis=0)
        -v * upwind(v, v, axis=1)
        + NU * laplacian(v)
    )

    return du, dv


def rk4_reference(u, v, h):

    k1u, k1v = burgers_rhs(u, v)

    k2u, k2v = burgers_rhs(
        u + 0.5 * h * k1u,
        v + 0.5 * h * k1v
    )

    k3u, k3v = burgers_rhs(
        u + 0.5 * h * k2u,
        v + 0.5 * h * k2v
    )

    k4u, k4v = burgers_rhs(
        u + h * k3u,
        v + h * k3v
    )

    u_next = u + h / 6 * (
        k1u + 2*k2u + 2*k3u + k4u
    )

    v_next = v + h / 6 * (
        k1v + 2*k2v + 2*k3v + k4v
    )

    return u_next, v_next


def reference_trajectory(u0, v0):

    u = u0.copy()
    v = v0.copy()

    snapshots = [np.stack([u, v])]

    for step in range(num_internal_steps):

        u, v = rk4_reference(u, v, SIM_DT)

        if not (
            np.isfinite(u).all()
            and np.isfinite(v).all()
        ):
            raise RuntimeError(
                "Reference PDE simulation diverged"
            )

        if (step + 1) % save_every == 0:

            snapshots.append(
                np.stack([u, v])
            )

    return np.asarray(
        snapshots,
        dtype=np.float32
    )


def generate_dataset(path):
    if path.exists():
        raise FileExistsError(f"{path} already exists; use another output path.")
    rng = np.random.default_rng(SEED)
    datasets = []
    for count, label in ((TRAIN_COUNT, "train"), (VAL_COUNT, "val"),
                         (TEST_COUNT, "development")):
        rows = []
        for i in range(count):
            u0, v0 = sample_initial(rng)
            rows.append(reference_trajectory(u0, v0))
            if (i + 1) % 4 == 0:
                print(f"{label}: {i+1}/{count}", flush=True)
        datasets.append(np.stack(rows))
    train, val, development = datasets
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, train=train, val=val, test=development, times=times,
        seed=SEED, grid_size=N, train_count=TRAIN_COUNT, val_count=VAL_COUNT,
        test_count=TEST_COUNT, nu=NU, sim_dt=SIM_DT,
    )
    print(f"Saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "reference_data" / "data.npz")
    generate_dataset(parser.parse_args().output)
