"""Compare PyTorch PINN and FTCS on a heat equation with an exact solution."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn


FINAL_TIME = 0.1


def solution(model, coordinates):
    x, t = coordinates.split(1, dim=1)
    normalized = torch.cat((2 * x - 1, 2 * t / FINAL_TIME - 1), dim=1)
    # Enforce zero boundary values and the initial sine profile by construction.
    return torch.sin(torch.pi * x) * (1 + (t / FINAL_TIME) * model(normalized))


def gradient(values, coordinates):
    return torch.autograd.grad(values.sum(), coordinates, create_graph=True)[0]


def residual(values, coordinates):
    first = gradient(values, coordinates)
    second_x = gradient(first[:, :1], coordinates)[:, :1]
    return first[:, 1:] - second_x


def train(seed, steps, points):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32),
                          nn.Tanh(), nn.Linear(32, 1)).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    domain = torch.tensor([1.0, FINAL_TIME], dtype=torch.float64)
    for _ in range(steps):
        coordinates = (torch.rand(points, 2, dtype=torch.float64) * domain).requires_grad_()
        optimizer.zero_grad()
        loss = residual(solution(model, coordinates), coordinates).square().mean()
        loss.backward()
        optimizer.step()
    return model


def ftcs(intervals):
    x = np.linspace(0, 1, intervals + 1)
    steps = int(np.ceil(FINAL_TIME * intervals**2 / 0.4))
    r = FINAL_TIME * intervals**2 / steps
    u = np.sin(np.pi * x)
    u[[0, -1]] = 0
    for _ in range(steps):
        u[1:-1] += r * (u[:-2] - 2 * u[1:-1] + u[2:])
    return x, u


def metrics(prediction, exact):
    error = prediction - exact
    return {"rmse": float(np.sqrt(np.mean(error**2))),
            "max_abs": float(np.max(np.abs(error)))}


def verify_math():
    # Check the same derivative pipeline on the known exact solution.
    coords = torch.tensor([[0.25, 0.01], [0.6, 0.075]],
                          dtype=torch.float64, requires_grad=True)
    x, t = coords.split(1, dim=1)
    exact = torch.exp(-torch.pi**2 * t) * torch.sin(torch.pi * x)
    assert residual(exact, coords).abs().max().item() < 1e-12
    # Compare the curvature of a smooth unit to ReLU away from its kink.
    x = torch.tensor([[0.4]], dtype=torch.float64, requires_grad=True)
    tanh_curvature = gradient(gradient(x.tanh(), x), x).item()
    relu_curvature = gradient(gradient(x.relu(), x), x).item()
    assert abs(tanh_curvature) > 0.1 and relu_curvature == 0
    errors = []
    for intervals in (20, 40, 80):
        grid, approximation = ftcs(intervals)
        exact = np.exp(-np.pi**2 * FINAL_TIME) * np.sin(np.pi * grid)
        errors.append(metrics(approximation, exact)["max_abs"])
    assert min(np.log2(np.asarray(errors[:-1]) / errors[1:])) > 1.8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--points", type=int, default=256)
    parser.add_argument("--intervals", type=int, default=80)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.steps < 1 or args.points < 1 or args.intervals < 2:
        parser.error("Use at least one step, one sample, and two spatial intervals.")

    torch.set_num_threads(1)
    verify_math()
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    x, baseline = ftcs(args.intervals)
    baseline_seconds = perf_counter() - started
    exact = np.exp(-np.pi**2 * FINAL_TIME) * np.sin(np.pi * x)
    report = {
        "time": FINAL_TIME, "intervals": args.intervals,
        "numpy": np.__version__, "torch": torch.__version__,
        "steps": args.steps, "collocation_points_per_step": args.points,
        "ftcs": {**metrics(baseline, exact), "solve_seconds": baseline_seconds},
        "pinn": [],
    }
    predictions = []
    evaluation = torch.from_numpy(np.column_stack((x, np.full_like(x, FINAL_TIME))))
    for seed in args.seeds:
        started = perf_counter()
        model = train(seed, args.steps, args.points)
        train_seconds = perf_counter() - started
        started = perf_counter()
        with torch.no_grad():
            prediction = solution(model, evaluation).flatten().numpy()
        evaluation_seconds = perf_counter() - started
        predictions.append(prediction)
        report["pinn"].append({"seed": seed, **metrics(prediction, exact),
                               "train_seconds": train_seconds,
                               "prediction_seconds": evaluation_seconds})
    with (args.output / "profiles.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "exact", "ftcs", *[f"pinn_seed_{seed}" for seed in args.seeds]])
        writer.writerows(zip(x, exact, baseline, *predictions))
    summary = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
