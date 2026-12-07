# Assignment 2 student starter

Use the shared trainer to implement the experiments in the
[handout](../../worksheets/hparam_invariants/README.md).
This starter supplies the language-model baseline, data preparation, and
measurement hooks. Source sweeps for P1(a,b,d,e) and P2(a) are supplied. New target experiments,
parameterization recipes, and analysis are student work.

## Setup and launch

Use the same one-time setup as [the course README](../../README.md): install
with `uv sync`, run `uv run modal setup`, and set the three student-facing
fields near the top of `utils.py`:

```python
CONFIG_MODAL_ENVIRONMENT = "YOUR_ASSIGNED_ENVIRONMENT"
CONFIG_WANDB_ENTITY = "YOUR_WANDB_USERNAME_OR_TEAM"
CONFIG_WANDB_PROJECT = "assignments"
```

Reuse your A1 settings and W&B secret if you already configured them. Set the
Modal CLI environment to the same assigned environment with
`uv run modal config set-environment YOUR_ASSIGNED_ENVIRONMENT`.
The course README describes creating the `dl-alchemy-wandb` secret if needed.

## Analyze the supplied sweeps first

P1(a,b,d,e) and P2(a) use 78 supplied source runs. Do not launch those sweeps again.
The [W&B project](https://wandb.ai/hashimoto-group/public-alchemy/overview)
contains all 78 supplied runs, including the cosine AdamW and linear Hyperball
source sweeps, and is publicly readable without logging in. The bundled CSV
also works offline.
List the configurations and direct run links for a part:

```sh
uv run python -m experiments.a2.provided_sweeps --part P1a --links
```

Use `P1b` only after recording your predictions for its larger budgets, and
`P2a` for the joint grids. Use `P1e` for cosine AdamW and `P1d` for linear
Hyperball at the three P1(a) budgets; reuse `P1a` as the control.
Omit `--links` to print the measurements as JSON.
Neither command launches training or requires W&B credentials. In Python:

```python
from experiments.a2.provided_sweeps import load, reference_diagnostics
rows = load('P1a')  # tokens, learning_rate, weight_decay, final_val_loss, ...
# TODO: fit the loss curves and make your own plots.
```

The [data README](../../worksheets/hparam_invariants/data/README.md) describes
the columns and width-512 diagnostic logs for P4.2. Fit the scaling laws and
make target predictions from these measurements.

P1(c)'s 4.9152B target sweep and both predicted-LR runs are **not provided**.
After fitting your two laws, pass your predicted LRs to the target launcher:

```sh
python -m experiments.a2.p1_learning_rate --predicted-lrs 0.003727 0.002227
# Stage Slurm files without submitting: add --dry-run.
# Submit the five configurations: add --execute.
```

The two `--predicted-lrs` values are ordered as the all-six-budget prediction
and the larger-three-budget prediction. The Slurm launcher combines them with
`0.0015`, `0.003`, and `0.006`, and deduplicates exact matches. It defaults to
H100/H200/B200/L40S eligibility with all five tasks allowed to run concurrently.
Use a shared cluster Python environment; B200 eligibility requires PyTorch
>=2.7 with CUDA >=12.8. Configure the local dataset paths and W&B settings
before submission. `--gpu`, `--max-parallel-runs`, `--partition`, `--account`,
`--qos`, and `--time-limit` are forwarded to the Slurm helper.
Use the config factory below to construct P2(c)'s target experiments.

The separate Modal launcher uses your configured Modal environment, course data mount,
private output volume, and W&B settings. It first prepares
each requested training prefix on a CPU worker, then launches independent
training runs concurrently through the shared launcher. Existing compatible
prefixes are reused. No data paths need to be filled in.

Training data is globally permuted with seed 42 before selecting the first N
sequences. Different budgets share the same training prefix.
The raw source is mounted at
`/root/shared_data/datasets/dclm_9p6m_ctx1024/train`; prepared prefixes are stored
under `/root/data/datasets/a2-global-prefixes` in your writable volume. Validation uses
the shared unshuffled validation split. These container paths are supplied by
the launcher, not paths that need to exist on your laptop.

The baseline uses 1% warmup followed by **linear LR decay**, AdamW coefficients
(.9, .95), QK normalization, unscaled RoPE, and the batching settings below.

The supplied measurements use these model and data settings. See the
[measurement guide](../../worksheets/hparam_invariants/data/README.md)
for run configurations, diagnostics, and worked-example measurements.
The baseline uses AdamW (epsilon `1e-8`, fused on CUDA). It caps
microbatch size at 64 sequences:
`microbatch_size = min(batch_size, 64)` and
`num_micro_batches = batch_size // microbatch_size`. Batches above 64 must be
multiples of 64. Thus batches 8/16/32/64 use one microbatch, 128 uses two, and
256 uses four. Model size also affects peak memory.

Incomplete final accumulation groups are skipped,
and included microbatch mean losses have equal weight. At 614.4M requested
tokens, batch 128 skips 64 sequences and batch 256 skips 192 (about 0.011%
and 0.032%). Without accumulation, the final partial batch is kept. Accumulated
runs skip compilation and can differ numerically
from full-batch execution. Record explicit overrides and actual processed
budgets when comparing runs.
For warmup followed by constant LR, use `lr_schedule='wsd0'`;
the optional cosine comparison uses `'cos'`.

For a custom sweep, use the same factory without path arguments:

```python
from experiments.a2.modal_launcher import config, launch_training_jobs

RUNS = [config(tokens=153_600_000, batch=128, learning_rate=.0015,
               weight_decay=.1, run_name_suffix='a2-my-comparison')]

if __name__ == '__main__':
    launch_training_jobs(RUNS)
```

For local CUDA runs, `baseline.config(train_path, val_path, ...)` and
`data.stage_prefix` remain available. Follow [the local GPU guide](../../gpu/README.md)
to download data, prepare each prefix once, and use the same prepared prefix
across comparisons. The Modal commands above do not require this local workflow.

## Hyperball and Muon

Both implementations are included; no additional package is required. The A2
Modal config factory selects their optimizer builder automatically.

For P1(d), pass your predicted or swept LR to:

```python
from experiments.a2.modal_launcher import config, launch_training_jobs

def hyperball_run(lr):
    return config(tokens=1_228_800_000, optimizer_name='adamh',
                  learning_rate=lr, weight_decay=0.,
                  run_name_suffix='a2-hyperball-target')
```

Launch your chosen configurations with `launch_training_jobs(RUNS)`.
[`hyperball.py`](hyperball.py) supplies AdamH for linear-layer weights,
including the readout. Embeddings, normalization parameters, and biases use
ordinary Adam at `(0.000656 / 0.00630) * learning_rate`, matching the supplied
Hyperball runs. Both groups follow the same scheduler; epsilon is `1e-8`.
Hyperball requires zero weight decay. Keep the fallback LR ratio fixed for P1(d).

For the optional Muon exploration:

```python
muon_run = config(
    optimizer_name='muon', learning_rate=.02, weight_decay=.1,
    optimizer_kwargs={'adam_learning_rate': 3e-4, 'momentum': .95},
    run_name_suffix='a2-muon-exploration',
)
```

These are starting settings, not tuned assignment results. Tune Muon's LR and
the auxiliary AdamW LR separately. [`muon.py`](muon.py) uses five BF16
Newton–Schulz steps, Nesterov momentum, and the upstream rectangular-matrix
factor `sqrt(max(1, rows / columns))`. Hidden linear weights use Muon;
embedding, readout, normalization, and bias parameters use AdamW. Weight decay
applies to hidden and readout weights; embedding, normalization, and bias
parameters are exempt. The auxiliary AdamW uses the config's betas and epsilon
`1e-8`. Both optimizers' groups follow the configured LR schedule.

The Muon implementation is adapted from
[KellerJordan/Muon](https://github.com/KellerJordan/Muon/tree/f98f1cacc0263b04290753e32be8d498c1efc806)
under its [MIT license](licenses/Muon.txt). It supports one device without
initializing a distributed process group. Missing gradients are skipped, and
optimizer steps preserve the recorded gradients.

For local training, set
`optimizer_builder='experiments.a2.optimizers:build_optimizer'` alongside the
optimizer name in `TrainConfig`; pass optional settings in `optimizer_kwargs`.
Muon routing expects an output module named `lm_head` or `head`.
For custom parameter groups, use `AdamH` or `SingleDeviceMuonWithAuxAdam`
directly in your optimizer factory. Width/depth initialization, readout
multipliers, and parameter-group scaling remain student work.

## Implement the experiments

P1 and P2 analyze supplied source sweeps and train new target configurations. P4.1 derives and
tests parameterization rules in a five-step Transformer; P4.2 returns to the
course model for longer training. P3.1 is an independent noisy-quadratic
simulation, and P3.2 tests its predictions in the language model.

The extension interfaces are:

- **Model:** `model_builder='your_module:YourModel'` and `model_builder_kwargs`.
  The builder receives the model config, `dtype`, `qk_norm`,
  `tie_word_embeddings`, and `dropout`. It may implement
  `initialize_parameters()` and `post_initialize()`. Forward behavior should
  be established in its constructor so it survives checkpoint loading.
- **Optimizer:** `optimizer_builder='your_module:build_optimizer'` and
  `optimizer_kwargs`. The factory receives the model, optimizer name, LR,
  WD, moment coefficients, and these extra arguments. The A2 baseline leaves
  `optimizer_builder=None` and `optimizer_kwargs={}`, using the
  shared optimizer (epsilon `1e-8`, fused AdamW on CUDA). Implement your own
  builder for parameter-group scaling rules. For a zero-momentum AdamW
  ablation, pass `beta1=0.0`, as required by the shared optimizer's float betas.
- **Run names:** Give custom architectures descriptive `model_config.name`
  values. Use distinct `run_name_suffix` values for custom optimizer/model
  settings and accumulation choices, so experiments save to separate directories.
- **Measurements:** `metric_loggers` accepts `MetricLogger(event, fn)` from
  `metric_logging.py`. Events include `AFTER_BACKWARD`, `AFTER_TRAIN_STEP`, and
  `AFTER_EVAL`. Loggers may implement `setup(context)` and `close()` and work
  when `wandb_online=True` (the default). These hooks write the local diagnostic
  files used in P4.2. Keep logging enabled when collecting those measurements.


Use FP32 for the width stress test and BF16 autocast with FP32 residual additions
for the depth stress test. The stress model uses the course gated-SiLU architecture
and context length 1024, with unscaled RoPE and untied embedding/readout.
Its five-step, constant-LR protocol differs from the longer-training baseline.
For alignment, use the handout's definition and each matrix's actual fan-in.
The before/after-update hooks can bracket each optimizer update.

For P4.2, implement the readout scaling derived in the handout in your custom
model builder. Pass its settings through `model_builder_kwargs` and establish
forward behavior in the constructor so saved models and checkpoints reconstruct
it. The P4.1 stress scaffold separately provides `model.output_multiplier`.


## Reuse measurements across problems

Reuse the supplied P1/P2 configurations wherever later questions request them.
For P4.2's width-512 source, `reference_diagnostics()` returns feature and
alignment records; select fixed-input feature probes with
`record['kind'] == 'fixed_batch'`. Do not retrain this reference just to obtain
its diagnostics. The measurement guide describes the fields and checkpoints.
Other widths and target experiments still require training.

Baseline feature and actual-update alignment logs are enabled by default on new
runs. Keep them from the beginning of training. Each run writes `features.jsonl`
and `alignment.jsonl` beneath its output directory.
W&B shows per-matrix curves under `logging/alignment`, readout alignment under
`logging/readout_alignment`, and combined plots under `alignment_charts`.
Alignment curves use completed optimizer updates on the x-axis; undefined
ratios are omitted. The JSON logs are also available in the run's Files tab.

## P4.1: supplied Transformer scaffold

The architecture and five-update experiment driver are in
[`stress.py`](stress.py). Complete **only the two policy functions** in
[`p41_student.py`](p41_student.py) to start an experiment:

1. `initialize(model)`: initialize every parameter and set any forward multipliers
   from your derivation. Parameters initially contain NaNs so omitted weights
   cannot silently use PyTorch's default initialization.
2. `parameter_groups(model, base_lr)`: return Adam groups containing `params`,
   `lr`, and `eps`. Include every parameter exactly once. The runner supplies
   coefficients (.9, .95), zero weight decay, and constant group LRs.

The model has untied embedding/readout,
pre-RMSNorm, causal attention, QK normalization, unscaled RoPE, and gated-SiLU
feedforward layers with inner width 3.5 times hidden width. Context length is
1024 and head dimension is 64. There are no biases, dropout, gradient clipping,
or warmup. For width comparisons, use `--precision fp32`: all computation is FP32,
attention uses the PyTorch math backend, and TF32 is disabled. For depth
comparisons, use `--precision mp`: BF16 autocast with FP32 parameters, gradients,
Adam states, and residual additions. This driver is separate from the
longer-training P1 baseline.

After implementing the two functions, launch one configuration from your laptop:

```sh
uv run python -m experiments.a2.modal_stress \
  --width 640 --depth 2 --head-dim 64 --precision fp32 --lr .001 \
  --output my-policy-width640-lr001.json
```

This uses your existing course Modal environment and saves the JSON in your
private volume under `/a2-stress/`. It also logs losses, alignment curves, and
plots to your configured W&B project using the `dl-alchemy-wandb` secret.
Use `--no-wandb` for a local-output-only run. Download the JSON with `uv run modal volume get
VOLUME_NAME /a2-stress/my-policy-width640-lr001.json ./`; use the volume name
printed in your setup (`volume-dl_alchemy` by default) and your assigned Modal
environment. Use a unique filename for every run.

If you already have a CUDA worker with the course data mounted at
`/root/shared_data`, the equivalent direct command is:

```sh
uv run python -m experiments.a2.p41_student \
  --train-path /root/shared_data/datasets/dclm_9p6m_ctx1024/train \
  --val-path /root/shared_data/datasets/dclm_9p6m_ctx1024/val \
  --width 640 --depth 2 --head-dim 64 --precision fp32 --lr .001 \
  --output output/p31/my-policy-width640-lr001.json
```

For width comparisons, use widths 640, 2560, and 5120.
For depth comparisons, use width 64, head dimension 64, and `--precision mp`,
and change `--depth` among 2, 100, and 1000.
Implement each requested depth policy in the same two functions. Use distinct
output names for different policies and LRs; existing files are never overwritten.
You can call `stress.run` from your own sweep or existing remote launcher.
Nothing launches when either module is imported.

`load_tokens` reads a fixed contiguous token prefix from each prepared DCLM
split and rechunks it into length-1024 sequences. Reuse the same train and
validation tensors across all policies and LRs. The CLI reads 320 training
sequences (five batches of 64) and 64 validation sequences. It does not download
data or stage a new Modal volume. Microbatches accumulate to the full batch
before an update; changing `--microbatch` changes memory use, not the number
of optimizer updates. Segment checkpointing reduces activation memory at depth.

Parameter names are `embed.weight`, `head.weight`, `norm.weight`, and
`blocks.<i>.{q,k,v,o,gate,up,down,norm1,norm2,qnorm,knorm}.weight`.
`model.output_multiplier` multiplies the final normalized input to the readout.
Each `block.residual_multiplier` multiplies its attention and feedforward branch
before residual addition. Set both multipliers according to your prescription.

The JSON records loss and fixed-input diagnostics at steps 0 through 5:

- `history`: validation loss, logit RMS, normalized-feature RMS/movement,
  residual RMS before normalization, and branch RMS before its multiplier.
  Movement is the RMS change from initialization, pooled over probe sequences,
  token positions, and hidden coordinates; relative movement divides by initial
  feature RMS. Feature probes use the first, midpoint, and last block's first RMSNorm output,
  plus the final RMSNorm output. Block indices are zero-based and included.
- `alignment`: actual single-update measurements for every block's seven matrices
  and the readout. Inputs come from the preceding probe, before that update;
  each record includes the actual matrix fan-in and `alpha`, the alignment
  exponent defined in the handout (the logarithm of the RMS ratio with base
  equal to fan-in). Undefined
  alignment exponents are `null`, with the reason recorded in `status`.
- Configuration, parameter-group LRs/stabilizers, forward multipliers, and token
  hashes identify the run. Select/fill your own policy name in the output filename.

Validation loss uses all supplied validation inputs; feature/alignment probes
use the first eight. Alignment snapshots live on CPU and are transferred one
matrix at a time for measurement. `--no-alignment` omits those snapshots when
only the depth feature diagnostics are needed. Sweep selection, curve fitting,
and plotting remain student work.

## P3 settings

P3.1 fixes the NQM second-moment coefficient at beta2=.95. P3.2 uses
614.4M tokens; pass `tokens=614_400_000` explicitly to the config factory.
The config factory defaults to 153.6M tokens.

The batch-switching example also uses 614.4M tokens, switching from total
batch 64 to 128 at exactly 307.2M tokens. It compares initialization seeds
42, 43, and 44 at fixed token order, peak LR .0015, and initial WD 1.6.
Implement the switching policies and preserve Adam moments; the LR schedule
continues by tokens processed. The starter does not implement the switching policies. The handout includes
the example-question answer key for checking your interpretation.

## Readout--feature-change alignment probes

Use `readout_alignment.movement` for the requested $S(V_0,h_t-h_0)$,
where $V_0$ is the initial readout and $h_t$ is the final RMSNorm output
before the readout multiplier. The record contains `ratio`, `omega`
(the base-width logarithm), RMS components, and `status`. Zero feature
movement has `omega: null`. The action is measured in FP32 even during BF16
training, with output tiles to bound workspace. Initial weights and features
are retained for the movement probe; P4.2 saves them in `initial_features.pt`
for checkpoint resume.

In P4.2 these fields are in `features.jsonl`. In the P4.1 student scaffold they
are in each `history` row.
The readout probes remain enabled when per-matrix update alignment is disabled.

## Interpreting finite-width effects

The baseline embedding scale decreases as `1/width`, so RMSNorm epsilon can dominate
normalization; clipping can also vary with width. Compare the feature RMS logs
and `gradients.jsonl` (pre-clipping norm, embedding fraction of squared gradient
norm, and clipping coefficient) before attributing a difference solely to muP.
Matched ablations are optional, with no extra required GPU runs.

See [runtime details](RUNTIME.md) for checkpoints, batching, and diagnostics.
With positive warmup, the first update uses zero LR, and the scheduler reaches
zero again after the last update. W&B records the LR applied to each update.

### P1(d) Hyperball target sweep on Slurm

`python -m experiments.a2.p1_hyperball` previews six runs at 1.2288B tokens:
LRs 0.006, 0.008358, 0.01, 0.0105, 0.015, and 0.03. The two non-grid
values are validation-based extrapolations from the eight-point and four-point
quadratic fits. Hyperball uses zero weight decay; diagnostic probes are disabled,
while ordinary loss logging remains enabled.

From the prepared cluster environment:

```bash
source .env.cluster
.venv-cluster/bin/python -m experiments.a2.p1_hyperball --execute --gpu H100,H200,B200,L40S
```

Omit `--execute` to preview or use `--dry-run` to stage without submitting.
The launcher saves the job IDs and manifest location in `submitted_jobs.json`
inside the staging directory. Generated Slurm scripts source the optional,
gitignored `.env.wandb` on the compute node before launching Python. Set
`WANDB_API_KEY`, `WANDB_MODE=online`, `WANDB_ENTITY`, and `WANDB_PROJECT` there
to enable live logging, overriding the offline mode inherited from `.env.cluster`.
Keep this file readable only by its owner (`chmod 600 .env.wandb`). Online jobs
fail early if the file's API-key placeholder is empty. Already-submitted jobs
retain their previously staged scripts; this change applies to new submissions.

### P2(a) Gaussian-process heatmaps

```bash
.venv-cluster/bin/python -m experiments.a2.plot_p2a_gp
# Reproduce using the cached W&B histories:
.venv-cluster/bin/python -m experiments.a2.plot_p2a_gp --offline
```

Produces `plots/p2/p2a_gp_loss_heatmaps.png` and `.pdf` using final logged validation
loss for the 36 supplied P2(a) runs, nine at each token budget. Each budget has
an independent Matérn-5/2 GP in natural-log LR and WD coordinates, with separate
learned length scales, normalized targets, and numerical jitter only. Kernel
parameters maximize marginal likelihood using ten additional optimizer restarts.
Length-scale bounds are 0.05–20 in natural-log units; normalized signal-variance
bounds are 0.001–1000. Predictions and minimum searches stay inside the measured
rectangle. Each budget has its own final-validation-loss color scale.

`data/p2a_gp/` contains the measurements with source/history paths, fitted
parameters and optimizer warnings (`gp_fits.json`), predictions from refitting
on eight runs and holding out the ninth (`leave_one_out.csv`), and NumPy `.npz`
grids of posterior mean and latent standard deviation. Full histories are cached
there or reused from P1(a/b). Latent uncertainty is conditional on the fitted
kernel; it does not include kernel-parameter uncertainty or measured seed noise.
The 153.6M and 614.4M fits learn length scales shorter than grid spacing (the
latter reaches its lower bound), so their narrow features and fitted minima
are weakly constrained by these nine observations.

`python -m experiments.a2.plot_p2a_contours` uses these cached measurements and
GP grids to produce separate 2×2 figures, `plots/p2/p2a_gp_contours.png` and
`plots/p2/p2a_quadratic_contours.png`, with matching PDF exports. The quadratic
is a six-coefficient least-squares fit in natural-log LR and WD, including the
interaction term. Each budget has its own loss color scale; contour levels and
color limits match for that budget across the two figures. Captions
report coefficients, in-domain minima, and leave-one-out RMSE; full coefficients,
Hessian eigenvalues, source run IDs, and held-out predictions are saved in
`data/p2a_gp/quadratic_fits.json`. Quadratic minima are found by checking interior
stationary points, edge minima, and corners of the observed rectangle.

### Figure output directories

Assignment figures are grouped by problem under `experiments/a2/plots/`:
`p1/` contains Problem 1 figures, `p2/` contains Problem 2 figures, and future
problems should use `p3/`, etc. PNG previews and PDF exports live together.
Plotting scripts use `experiments.a2.plot_paths.plot_path(problem, filename)`
to create and resolve these directories independently of the working directory.
Cached measurements and fitted parameters remain in `experiments/a2/data/`.

For P2(b), run `python -m experiments.a2.plot_p2b` to create
`plots/p2/p2b_quadratic_product_contours.png` and `.pdf`. This separate 2×2
figure uses peak LR and WD on log–log axes and overlays the line
`eta * lambda = eta_opt * lambda_opt` through each budget's quadratic optimum.
Each panel reports its own optimal product; the line is clipped to the observed
LR–WD rectangle. It reuses the P2(a) measurements and quadratic fitting code.
The P2(b) figure also overlays the least- and greatest-curvature Hessian
eigendirections through each optimum, computed in `(ln LR, ln WD)` coordinates.
Captions report their eigenvalues; eigenvectors are saved as columns in
`quadratic_fits.json`. For a unit eigenvector with eigenvalue kappa, a log-space
step t from a stationary optimum changes the fitted loss by `kappa*t^2/2`.

Optimal-setting figures have separate entry points: `python -m
experiments.a2.plot_p2a_run_settings` writes the two-panel LR/WD figure
`plots/p2/p2a_run_settings_vs_tokens.png`, while `python -m
experiments.a2.plot_p2b_run_settings` writes the three-panel LR/WD/product figure
`plots/p2/p2b_run_settings_vs_tokens.png`. Both also export PDF.

### P2(c) product-rule target jobs

`python -m experiments.a2.plot_p2c` saves the four-budget product-law fit and
2.4576B prediction in `data/p2c/product_prediction.json`, and exports the
extrapolation figure. `python -m experiments.a2.p2_joint_scaling` previews the
four approved target configs from `data/p2c/proposed_jobs.json`.
To submit with the prepared environment:

```bash
source .env.cluster
source .env.wandb
.venv-cluster/bin/python -m experiments.a2.p2_joint_scaling --execute
```

The launcher defaults to `mit_preemptable`, H100/H200/B200/L40S eligibility,
and four concurrent single-GPU jobs. It saves submission IDs and log/manifest
paths in `data/p2c/submitted_jobs.json`. The supplied P1(b) run `x8vfmzpi`
provides the LR=.003, WD=.1 baseline; no duplicate is submitted.

The P2(c) figure now includes target settings A–E and a final-validation-loss bar
chart, using four completed Slurm runs plus supplied baseline `x8vfmzpi`.
`export_p2c_run_losses.py` documents the isolated legacy W&B reader command for
exporting full local binary histories to JSONL; it verifies all 37,500 optimizer
updates and the final validation step. `data/p2c/target_run_losses.json` records
losses and provenance. Regenerate the figure with `python -m experiments.a2.plot_p2c`.
The original product prediction is retained and checked against the source-only fit.

## P3.1: CPU noisy quadratic simulator

[`nqm.py`](nqm.py) implements the 2D and scalar models, SGD (including momentum),
and PyTorch Adam. The assignment's RMSProp is Adam with `beta1=0`, not
`torch.optim.RMSprop`. Learning rates are constant; no decay or warmup is used.

```python
from experiments.a2.nqm import simulate

result = simulate(batch_size=16, learning_rate=0.01, optimizer='adam')
print(result.mean_final_loss, result.final_loss_standard_error)
```

Each call defaults to 512 independent trajectories and fresh random draws.
Pass `seed=42` to reproduce a particular simulation; the returned `seed` records
the seed actually used, including for unseeded calls. Samples within a call are
independent; explicitly reusing a seed across calls reuses the random draws.
The simulator uses CPU float64 and leaves the global PyTorch RNG untouched.

Defaults are N=8192, H=diag(1,10), initial variances (1,0.1), and noise covariance
I/B. Use `model='scalar'` for H=1 and initial variance 2, `sigma` for noise standard
deviation before division by sqrt(B), and `momentum` for SGD's coefficient.
Adam defaults to betas (0.9,0.95) and epsilon 1e-8. `samples` and `total_examples`
are configurable; assignment experiments should use at least 512 samples.
Batch size must divide N exactly. Divergent nonfinite trajectories raise an error.

The result retains every trajectory's initial/final weights and final loss,
and the ensemble mean loss at every update (including update zero).
`record_history=True` additionally retains each trajectory's weights and losses
at every update. This can use substantial memory for small batch sizes.
The standard error describes Monte Carlo uncertainty in the estimated mean,
not variation across individual trajectories. No sweeps or plots are run.

Validation: `OMP_NUM_THREADS=1 .venv-cluster/bin/python -m unittest tests.test_a2_nqm -v`.

The requested P3.1(a) source SGD sweep is in `p31_sgd_sweep.py`: batches
1,2,4,8,16,32,64 crossed with LRs 1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1.
Each of 49 settings uses 512 independent trajectories, a distinct recorded seed,
and N=8192. Submit with `.venv-cluster/bin/python -m experiments.a2.p31_sgd_sweep --execute`
(or `--dry-run` to stage only). Tasks request one CPU, 4 GiB and ten minutes in
`mit_normal`, with no GPUs. Results are stored in a unique directory under
`data/p3a/`: JSON summaries and NPZ arrays containing each trajectory's final
loss and initial/final weights, plus the ensemble mean learning curve. The
manifest records all settings and a simulator source hash. No fitting is done.

Extend the SGD sweep with `--execute --batches 128 256 512` (21 CPU tasks).
`plot_p31a.py` combines the source and extension results, retaining the original
power-law fit on B=1 through 64 only. New B=128,256,512 observations are held out
from that fit. Reproduce the figure with
`.venv-cluster/bin/python -m experiments.a2.plot_p31a`; outputs are under `plots/p3/`.
Use `--extra-data-dir` to supply other completed sweep directories, or pass the
flag without paths for a source-only figure. Error bars show Monte Carlo standard
errors of mean final loss, not uncertainty in the selected learning rates.

For P3.1(b), the same CPU launcher accepts `--optimizer adam` or
`--optimizer rmsprop`. The full grid uses
`--batches 1 2 4 8 16 32 64 128 256 512` (70 settings per optimizer).
`plot_p31b.py` creates a two-row, three-column figure: Adam above RMSProp,
with LR sweeps, best measured losses, and best tested LRs. Source fits use
only B<=64, with larger batches held out. Each source prediction is saved
before that script reads held-out results. The predicted LR itself is not
necessarily on the tested LR grid; no loss at that exact LR is claimed.

The LR grid extension adds 0.3 and 1.0 at all ten batch sizes for all three
optimizers (60 additional tasks), using `--learning-rates .3 1.0`. Submission
records are in `data/p3_lr_extension_jobs.json`. The launcher can use
`--partition mit_normal,mit_preemptable`; it excludes GPU-equipped nodes when
using this expanded pool. Every task remains CPU-only.

Nonfinite simulation outcomes are recorded as JSON with `status=nonfinite`,
the failing update in `reason`, and null final statistics; they are not silently
dropped or retried as scheduler failures. Finite trajectories retain NPZ data.
For SGD, eta>=0.2 is outside the quadratic's strict stability interval. The plot
marks the new rates as unstable rather than stretching the loss axis to their
explosive magnitudes. Exact outcomes remain in the raw files and summary CSV.
The regenerated P3(b) figure also includes the sigma=1 small-LR extension and
local refinement from P3(c), for 21 rates per batch. `plot_p31b.py` discovers
these runs through `data/p3c/grid_jobs.json` and `data/p3c_refined/jobs.json`.
Its fits still use only B<=64; refined records use
`source_power_law_refined_grid.json` and `plot_summary_refined.json`, preserving
the original nine-rate fits in `source_power_law_extended_grid.json`.

## P3.1(c): noise-scale sweeps (2D only)

`p31_noise_sweep.py` runs Adam and assignment-defined RMSProp at sigma=1,10,100,300,
with batches 1 through 512 (powers of two) and 13 LRs:
1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,0.1,0.3,1.
It reuses the 180 existing sigma=1 settings and adds 860 new settings, all with
512 independent trajectories. The scalar model is intentionally deferred.

Run `python -m experiments.a2.p31_noise_sweep submit-grid` to submit a new grid;
`--resume` skips already recorded submissions following a submission-limit rejection.
Multiple settings may share one CPU array task to respect Slurm submission limits;
each setting retains its own seed, JSON summary and NPZ raw results.
After the source settings finish, `submit-predictions` saves source-only fits
(B<=64) and submits eight independent batch-256 tests at the exact predicted LRs.
Predictions are saved before held-out results are read by the analysis.
All job manifests and source fits are under `data/p3c/`.

`python -m experiments.a2.plot_p31c` renders one two-row figure per sigma, with
Adam above RMSProp, using the combined 21-rate grids, plus an exponent-versus-noise
figure. Measured losses use ±1 Monte Carlo standard error;
no uncertainty is invented for the discrete grid-selected optimal LRs.

### Finer LR grid for P3.1(c)

`python -m experiments.a2.p31_refine plan` freezes a refinement plan from the
original saved minima. For each optimizer, sigma, and batch size, it adds four
log-spaced rates between the winning LR and each neighboring original LR:
eight new rates per setting, 640 simulations total. Each simulation still uses
512 independent trajectories and N=8192. The original 13 rates are retained,
giving 21 tested rates per batch. Boundary minima require an explicit new plan.

`python -m experiments.a2.p31_refine submit` submits eight CPU arrays, grouping
eight simulations per task. It skips groups recorded in
`data/p3c_refined/jobs.json`; inspect the scheduler before retrying an interrupted
submission. Plans, manifests, seeds, raw losses, and results are kept separately
from the original sweep under `data/p3c_refined/`.

After completion, `python -m experiments.a2.p31_refine plot` combines original
and refined measurements and writes `plots/p3/p31c_sigma*.{png,pdf}`
and `p31c_exponents_vs_sigma.{png,pdf}`. Power-law fits still use only
batch sizes 1–64; batches 128–512 remain excluded. The selected minima remain
grid estimates, and plotted loss standard errors do not include LR-selection
uncertainty. The refinement submission has a dependent plotting job recorded
in `data/p3c_refined/plot_job.json`. Superseded coarse-grid figures are removed;
the plotting entry points all use the current results and canonical filenames.

### Scalar curvature comparison

The 1D Adam/RMSProp experiments are isolated in `p31_scalar/`, with raw results
under `data/p3_scalar/` and figures under `plots/p3/scalar/`. See
`p31_scalar/README.md` for commands and the experimental protocol. They reuse
the validated simulator with `model='scalar'`; no 2D results are overwritten.

## P3.1(d): SGD momentum sweeps

`p31d_sgd.py` runs the four combinations B in {16,256}, mu in {0,0.9}
on the 2D quadratic with H=diag(1,10), noise covariance I/B, N=8192, and
512 independent trajectories per LR. The simulator's PyTorch SGD uses zero
dampening, no Nesterov term, and the recurrence s <- mu*s + g, w <- w - eta*s
with initial s=0. An independent matrix-power test verifies this update.

```bash
.venv-cluster/bin/python -m experiments.a2.p31d_sgd coarse
# After the seven coarse rates per configuration finish:
.venv-cluster/bin/python -m experiments.a2.p31d_sgd local
# After local refinements finish:
.venv-cluster/bin/python -m experiments.a2.plot_p31d_sgd
```

Coarse LRs are 10^(-4 + k/2), k=0,...,6. Refinement adds four rates on each
side of the coarse minimum, at eta_best * 10^(j/10) for j=±1,...,±4.
Candidates outside [1e-4,1e-1] are excluded; a boundary minimum is labeled
rather than treated as an unconstrained optimum. The frozen local plan, seeds,
manifests, raw losses, and final summaries live under `data/p3d_sgd/`.
The figure `plots/p3/p31d_sgd_momentum_lr_sweeps.{png,pdf}` has four side-by-side
panels, shared log scales, and ±1 Monte Carlo standard error bars. Captions
report the best tested LR and mean final loss for each configuration.

The current P3(d) figure uses 4096 trajectories per LR: seven extra independent
512-sample replicas are pooled with each original run. For B=256, mu=0, the
coarse grid extends to 1 with new rates 10^(-0.5) and 1, then fills missing
0.1-decade neighbors around the pooled minimum. New rates use eight independent
512-sample replicas. Run `python -m experiments.a2.p31d_sgd_precision grid`,
then `local` once the grid finishes, then `activate` once all results finish,
and regenerate with `python -m experiments.a2.plot_p31d_sgd`.
Records and the original 512-sample summary are in `data/p3d_sgd/precision_4096/`.
The extended panel retains the full loss range and has a zoomed inset around
the minimum, since no-momentum SGD is unstable for eta>=0.2 with this Hessian.

P3.1(d) Adam momentum sweeps are separate from the SGD results. Run
`python -m experiments.a2.p31d_adam coarse`, then `python -m experiments.a2.p31d_adam local`
after the coarse arrays finish, and `python -m experiments.a2.plot_p31d_adam`
after refinement completes. Both batch sizes (16, 256) are swept at each
beta1 (0, .9, .95, .97, .99), with beta2=.95, 8192 training examples and 4096
independent trajectories per LR (eight fresh 512-trajectory replicas).
The initial LR grid is 10^-4 through 10^-1 in half-decade steps; refinement
adds up to four points on each side of the coarse minimum at 0.1-decade
spacing within that range. Raw results and pooled summaries are retained in
`data/p3d_adam`; the five-panel PNG/PDF is `plots/p3/p31d_adam_momentum_lr_sweeps`.
Error bars show one Monte Carlo standard error, excluding LR-selection uncertainty.
To continue automatically while jobs are queued, run
`python -m experiments.a2.p31d_adam schedule` after coarse submission. An
`afterok` Slurm dependency launches refinement only after every coarse array
succeeds; another dependency renders the figure after all refinement arrays
succeed. Follow-up IDs and logs are recorded in `data/p3d_adam`.

For the boundary-limited Adam curves (B=256, beta1=0 and .9),
`python -m experiments.a2.p31d_adam_extend coarse` adds LR=10^-0.5 and 1;
`local` refines the updated minimum in 0.1-decade steps, and `activate`
validates and includes the completed extension in the standard Adam figure.
Every new LR retains 4096 trajectories. The original y-axis limits are saved
in `data/p3d_adam/extension_plot_limits.json`: the plot preserves those limits
and omits means above the upper limit, retaining raw measurements and the
omitted rows in the plot summary.

`python -m experiments.a2.plot_p31d_adam_tuned` creates the separate two-panel
`plots/p3/p31d_adam_tuned_vs_beta1` PNG/PDF: tuned LR and its mean final loss
versus beta1, comparing B=16 and 256. It reads the completed sweeps including
active extensions, records selected settings in `data/p3d_adam/tuned_vs_beta1_summary.json`,
and shows one-SE loss bars. Beta1 settings are explicitly categorical and
equally spaced for legibility; neither connecting lines nor error bars imply
an estimate of LR-selection uncertainty.

`python -m experiments.a2.plot_p31d_adam_learning_curves` plots saved mean
loss histories for the minimum-final-loss (beta1, LR) setting versus the
minimum-final-loss beta1=0 baseline, with B=16 and B=256 side by side.
Outputs: `plots/p3/p31d_adam_learning_curves.{png,pdf}` and
`data/p3d_adam/learning_curves_summary.json`. The x-axis counts processed
examples (optimizer updates times batch size). Bands show one SE across eight
independent 512-trajectory means; they exclude hyperparameter-selection
uncertainty. No simulation is rerun or smoothed. If the overall winner has
beta1=0, the two selections coincide and the caption explicitly says so.

### P3.2(a): language-model LR/batch sweep

`experiments.a2.p32_batch_lr` submits the nine missing settings at WD=.1,
614.4M tokens, AdamW betas=(.9,.95), linear decay with 1% warmup, and seeds 42.
The grids are B=8: {.000375,.00075,.0015,.003}, B=16: {.00075,.0015,.006},
and B=32: {.0015,.006}; existing compatible dla-1 runs supply other points.
Microbatch size equals B. Export the shared-storage paths before invoking it:

```bash
export DL_ALCHEMY_DATA_DIR=/orcd/pool/014/danialht/dla-assignments/data
export DL_ALCHEMY_MODEL_DIR=/orcd/pool/014/danialht/dla-assignments/ckpts
set -a
source .env.wandb
set +a
.venv-cluster/bin/python -m experiments.a2.p32_batch_lr --execute
```

Use `--dry-run` to stage without submitting. The launcher checks dataset paths
and refuses repeat submission when `data/batch_lm/p32a_submitted_jobs.json`
already exists. Default allocation: mit_preemptable, one H100/H200/B200/L40S,
8 CPUs, 64 GiB RAM, 12 hours, up to nine concurrent tasks. W&B logging is online.

### P3.2(b): source WD sweeps

With the same shared-storage exports and `.env.wandb` setup as P3.2(a), run
`python -m experiments.a2.p32_batch_wd --execute` (or `--dry-run`). This submits
11 source configurations at peak LR=.0015: B=8,16,32 each with WD=.025,.4,1.6;
B=64 with WD=.8,1.6. Other training settings match P3.2(a). Each task requests
one GPU and is eligible for `sched_mit_sloan_gpu_r8,mit_preemptable`, selecting
A100/H100/H200/B200/L40S. Online W&B tag: `a2-p32b-source-wd`.
The submission record is `data/batch_lm/p32b_source_submitted_jobs.json`.
This entry point contains no target B=128/256 runs: fit and freeze source
predictions before submitting those tests.

Render P3.2(b) with `python -m experiments.a2.plot_p32b`. It combines the 11
completed source WD runs, the three WD=.1 runs from P3.2(a), and the three
supplied B=64 source measurements. Outputs in `plots/p3/` are
`p32b_wd_tuning.{png,pdf}` and `p32b_policy_comparison.{png,pdf}`. Fits and
provenance are saved under `data/batch_lm/`; `p32b_frozen_predictions.json`
records source-only predictions before any target tests and refuses silently
changing those predictions on a later render. All-point log-WD quadratic
minima are provisional: their fit residuals are reported in the figure.
The policy comparison uses measured source minima, not quadratic minima.

P3.2 held-out overlays: `plot_p32a_lr` and `plot_p32b` read the 12 completed
`a2-p32b-tgt` runs cached in `data/batch_lm/shared_inventory.json` through
`p32_shared_targets.py`. All target measurements appear in the sweep plots;
diamonds identify the lowest final validation loss among tested target settings.
Targets never enter quadratic or power-law fits. Source fits remain restricted
to B=8–64, and `p32b_frozen_predictions.json` preserves the original predictions.
The two-panel policy comparison shows all tested target settings and their best
settings beside the predictions. Shared target settings differ from the exact
predictions; both LR minima are at the lower edge of the tested target grids.

P3.2(b) lower-LR target extension: `python -m experiments.a2.p32_target_low_lr --execute`
submits B=128 at LR=6e-4,1e-3 and B=256 at LR=1e-3,2e-3,
with WD=0.1 and 614.4M tokens. Logging is explicitly online to
`MIT-Deep-Learning-Alchemy/dla-shared-runs`; the default GPU pool spans
Sloan and mit_preemptable. Submission records prevent duplicate launches.
