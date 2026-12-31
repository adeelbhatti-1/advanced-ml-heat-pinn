# Advanced ML · Heat Equation PINN Benchmark

A course project on smooth activations, automatic differentiation, and
physics-informed training. A PyTorch network approximates the same heat
equation that a conventional explicit finite-difference solver solves.

The equation is u_t = u_xx on the unit interval. The walls are held at zero and
the initial profile is sin(pi*x). The reference is exp(-pi^2*t)*sin(pi*x).
The PINN applies the initial and boundary data through its trial function and
minimizes the mean squared interior residual using fresh collocation points.
The exact profile is used for verification only.

## Reproduce

Use Python 3.11 or 3.12 and a CPU environment.

    python -m pip install -r requirements.txt
    python heat_benchmark.py --steps 10 --seeds 0
    python heat_benchmark.py

The first command that runs the script is a smoke run. The default comparison
uses three seeds. It writes profiles.csv and metrics.json under results.
Both methods use the same test nodes and final time for RMSE and maximum error.
The report records FTCS solve time, PINN training time, and PINN prediction
time separately. The check suite verifies the heat-equation residual of the
exact solution, a tanh/ReLU curvature example, and FTCS refinement.

## Scope

This is one smooth forward problem. It uses no measured data and provides no
evidence of performance on stiff PDEs, irregular domains, or inverse problems.
The comparison fixes a test grid and training configuration. It does not match
error or runtime budgets. Dependency constraints are minimum versions, so the
report records the versions actually used. The paper and lecture files remain
sources for study and are not distributed in the repository.
