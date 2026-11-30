# P3.1(c): scalar curvature comparison

This experiment uses f(w)=w²/2, initial w~N(0,2) (variance 2), and gradient
noise variance sigma²/B. Adam and assignment-defined RMSProp (Adam beta1=0)
use beta2=.95, epsilon=1e-8, N=8192, CPU float64, and independent groups of
512 trajectories. Sigma is 1, 10, 100, or 300; batches are powers of two, 1–512.

Code lives here, raw data/manifests under `../data/p3_scalar/`, and PNG/PDF
figures under `../plots/p3/scalar/`. Shared simulator and CPU submission helpers
are reused with an explicit `model='scalar'`; their default remains 2D.

From the repository root, using the cluster Python environment:

```bash
.venv-cluster/bin/python -m experiments.a2.p31_scalar.sweep coarse
# Wait for all coarse results before planning refinements.
.venv-cluster/bin/python -m experiments.a2.p31_scalar.sweep local
# Wait for all local refinements before freezing source fits and testing them.
.venv-cluster/bin/python -m experiments.a2.p31_scalar.sweep prediction
# Wait for prediction-test results.
.venv-cluster/bin/python -m experiments.a2.p31_scalar.plot
```

The initial grid is 13 LRs from 1e-6 to 1. Local refinement adds four geometric
interior points on each side of the best tested LR, bracketed by neighboring
initial-grid rates. This produces 21 rates per batch. Boundary minima are
recorded in `boundary_cases.json`; affected optimizer/noise groups are held
for investigation rather than silently extrapolating an optimum.

Source power laws use batches 1–64 only. Fits and exact LR predictions for
B=256 are saved before prediction tests. Those predictions are tested in
independent simulations; larger batches are excluded from fitting. Raw final
losses and seeds are retained. Error bars show one Monte Carlo standard error;
they do not account for LR-selection uncertainty. The scalar sweep and exponent
figures share the 2D renderer and layout. Separate figures compare predicted
versus tuned loss at B=256 and the 1D/2D fitted exponents.

Submission records support resuming completed submission phases. Inspect the
scheduler before retrying after an interrupted sbatch call; the last accepted
job may not yet have been recorded.

## Additional sampling for the boundary case

The initial sigma=300, Adam, B=4 sweep had statistically indistinguishable
losses at the smallest LR and near the interior minimum. With user approval,
that entire curve uses eight independent batches of 512 trajectories per LR,
pooled to 4096 samples; all other curves retain 512. This applies to both the
13 original rates and eight local refinement rates. The pooled mean and
standard error include all trajectories, including between-replicate variation.

The extra replicas are submitted with `sweep resample-coarse` and
`sweep resample-local`. After coarse replicas finish, rerun `sweep local` to
plan the previously held group. Both replica phases must finish before
`sweep prediction`. `boundary_resolution.json` retains the original and pooled
curves and their selected minima; raw results are never discarded. The plots
explicitly identify the higher sample count for this one curve.

## Eightfold sampling at sigma=100

The sigma=100 curves for both optimizers use 4096 trajectories per LR and
batch size: the original 512 plus seven new independent replicas. The 21-rate
grid remains fixed. Additional jobs and the frozen plan live in
`../data/p3_scalar/sigma100_4096/`; original 512-trajectory source fits and
summaries are archived there before updating the canonical plots.

```bash
.venv-cluster/bin/python -m experiments.a2.p31_scalar.precision grid
# After all extra grid replicas complete:
.venv-cluster/bin/python -m experiments.a2.p31_scalar.precision prediction
# After the prediction tests complete:
.venv-cluster/bin/python -m experiments.a2.p31_scalar.plot
```

The prediction phase activates pooling, freezes new source-only fits, and tests
their exact predicted LRs at B=256 with 4096 trajectories. If a predicted LR
changes, eight fresh 512-trajectory replicas are used; if it is unchanged,
the original prediction test is reused with seven additional replicas. Original
predictions and test data are retained. Means and standard errors are computed
from all trajectories, including between-replicate variation. Captions identify
the new sample counts; other noise levels retain their existing measurements.
