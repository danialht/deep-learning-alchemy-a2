# Public A2 run inventory

Snapshot inspected on 2026-11-18 using the W&B public API.
Project: [hashimoto-group/public-alchemy](https://forge.coreweave.com/wandb/hashimoto-group/public-alchemy/overview).

The project contains **141 finished runs**: 78 assignment source runs, 54
worked-example runs, and 9 older compute-scaling runs. All 132 run IDs referenced
in the two bundled CSVs were present. There are no registered W&B Sweep objects;
“sweep” below means a collection of runs covering an experimental grid.

## Assignment source sweeps

| Part | Runs | Optimizer / schedule | Token budgets | Peak learning rates | Weight decay |
| --- | ---: | --- | --- | --- | --- |
| P1a | 9 | AdamW / linear | 153.6M, 307.2M, 614.4M | .0015, .003, .006 | .1 |
| P1b | 9 | AdamW / linear | 1.2288B, 1.8432B, 2.4576B | .0015, .003, .006 | .1 |
| P1d | 24 | Hyperball (`adamh`) / linear | 153.6M, 307.2M, 614.4M | .0003, .001, .0015, .003, .006, .01, .015, .03 | 0 |
| P1e | 9 | AdamW / cosine | 153.6M, 307.2M, 614.4M | .0015, .003, .006 | .1 |
| P2a | 36 | AdamW / linear | Four budgets below | Joint LR–WD grids | Varies |

Nine P2a runs also serve P1, so these rows represent **78 unique runs**, not 87.
Use the run IDs and `parts` labels in
[provided_sweeps.csv](../../worksheets/hparam_invariants/data/provided_sweeps.csv)
to select the designated runs. The live runs carry the `reference` tag.

The source runs use width 512, depth 8, context 1024, vocabulary 4096, batch 64,
model/data seed 42, QK normalization, unscaled RoPE, and 1% warmup. Hyperball's
listed LR applies to linear matrices; its ordinary-Adam group uses
`(0.000656 / 0.00630) * listed_lr`.

### P2a joint grids

Each row contains all nine combinations of LR and WD.

| Tokens | Peak learning rates | Weight decays |
| --- | --- | --- |
| 153.6M | .00075, .0015, .003 | .4, 1.6, 6.4 |
| 307.2M | .0015, .003, .006 | .1, .4, .8 |
| 614.4M | .0015, .003, .006 | .1, .2, .4 |
| 1.2288B | .0015, .003, .006 | .1, .2, .4 |

Record P1b predictions before inspecting its held-out losses, as requested by
the assignment. This inventory intentionally lists configurations, not results.

## Other experiment families

| Family / tag | Runs | Experimental grid |
| --- | ---: | --- |
| `delayed_weight_decay` | 9 | Decay every 1, 2, or 4 updates × model seeds 42–44; 153.6M tokens, LR .0015, WD .4 |
| `batch_switch` | 18 | Batch 64→128 halfway through 614.4M tokens: five LR/WD policies plus constant-batch-64 control × three seeds |
| `copied_width` | 27 | Width-640 baseline plus four LR policies at each of widths 2560 and 5120 × three seeds; five updates |
| `compute_scaling` | 9 | Older cosine AdamW runs: 153.6M/307.2M/614.4M tokens × LR .0015/.003/.006; WD .1 |

The first three families are indexed in
[example_measurements.csv](../../worksheets/hparam_invariants/data/example_measurements.csv).
They use model seeds 42, 43, and 44, with data seed fixed at 42.

The nine older runs use the previous Hugging Face implementation and are not
among the 78 designated assignment source runs. Keep them separate from P1e's
current cosine runs rather than pooling matching LR/token configurations.

## Available data

| Scope | Available measurements / files |
| --- | --- |
| All 141 runs | Run configuration, summary metrics, nonempty structured history, `config.yaml`, `requirements.txt`, `wandb-summary.json` |
| Assignment source sweeps | Training/validation losses, applied LR, optimizer step, progress, and timing summaries |
| Batch-switch examples | Training history, consumed/processed token counts, completed updates, final validation loss |
| Copied-width examples | Validation loss, logit RMS, and RMS/maximum logit discrepancies from the baseline |
| 96 runs | `output.log` console text |
| Reference run `jysl6iqh` | `features.jsonl`, `alignment.jsonl`, alignment tables, feature/gradient/readout metrics |

A nonempty history does not imply every metric was logged at every update.
Training and validation metrics can occupy separate history rows and have
very different logging frequencies. Summary metrics contain final/aggregated
values, not the full curve.

The detailed diagnostic reference is
[jysl6iqh](https://forge.coreweave.com/wandb/hashimoto-group/public-alchemy/runs/jysl6iqh):
width 512, depth 8, 153.6M tokens, LR .003, WD .1.
Only this run had `features.jsonl` and `alignment.jsonl` in the inspected run-file
list. The bundled
[reference_diagnostics.json](../../worksheets/hparam_invariants/data/reference_diagnostics.json)
also provides feature movement, residual/branch RMS, gradients/clipping, actual
update alignment, and readout alignment. See the
[data guide](../../worksheets/hparam_invariants/data/README.md) for field semantics.

No model checkpoint files were found in the run-file listings; this inventory
does not establish whether checkpoints exist separately as W&B artifacts.

The project supplies P1/P2 source data and the width-512 P4.2 reference. It does
not supply the 4.9152B target, the required general batch-size sweeps, or the
required µP width/depth sweeps. Copied-width examples are a different experiment.

## Retrieving complete loss curves

Use W&B's structured history API; parsing `output.log` is unnecessary.

| API / object | Python result | What it contains |
| --- | --- | --- |
| `run.config` | Dictionary | Hyperparameters and model/data settings |
| `run.summary` | Dictionary-like summary object | Final/aggregated metric values |
| `run.history()` | pandas DataFrame by default; list of dictionaries with `pandas=False` | Sampled history; defaults to approximately 500 samples |
| `run.scan_history()` | Paginated iterator yielding dictionaries | Unsampled history: all stored logged records |
| `run.file(name).download(...)` | Downloaded file | Original uploaded file, e.g. diagnostic JSONL |

For complete curves, prefer `scan_history()`. Its `page_size` controls how many
rows are fetched per request, not a limit on total rows. If `keys` is supplied,
only rows containing all requested keys are returned. Therefore do not request
both `train_loss` and `val_loss` together unless they were logged in the same
rows. Scanning without `keys` and filtering locally preserves both streams.

Example: stream the complete structured history to JSON Lines without pandas:

```python
import json
from pathlib import Path
import wandb

api = wandb.Api()
run = api.run("hashimoto-group/public-alchemy/jysl6iqh")
out = Path("experiments/a2/data/wandb") / run.id
out.mkdir(parents=True, exist_ok=True)

with (out / "history.jsonl").open("w") as f:
    for row in run.scan_history(page_size=1000):
        f.write(json.dumps(row) + "\n")

(out / "config.json").write_text(json.dumps(dict(run.config), indent=2))
```

This example downloads data only when executed. Public project access is
available through the API; depending on SDK configuration, `wandb.Api()` may
request authentication. The live inventory above was retrieved without
credentials through the public GraphQL endpoint at `https://api.wandb.ai/graphql`.

Each history row is a Python dictionary with metric names as keys and scalar
or nested JSON-compatible values. Missing metrics are absent or null. Preserve
`_step`, `optimizer_step`, `_timestamp`, and `_runtime` where available. For
these source runs, use `optimizer_step` for the training x-axis: W&B `_step`
counts logging records and need not equal optimizer updates.

Optional conversion for plotting or analysis (requires pandas; Parquet also
requires an engine such as pyarrow):

```python
import pandas as pd

history = pd.read_json(out / "history.jsonl", lines=True)
train_curve = history.loc[history["train_loss"].notna(),
                          ["optimizer_step", "train_loss"]]
val_curve = history.loc[history["val_loss"].notna(),
                        ["optimizer_step", "val_loss"]]
train_curve.to_csv(out / "train_loss.csv", index=False)
val_curve.to_csv(out / "val_loss.csv", index=False)
# history.to_parquet(out / "history.parquet", index=False)
```

JSONL preserves the original sparse records and nested diagnostic values. CSV
is convenient for flat loss curves. Parquet is compact and typed for larger
collections. These are export formats we choose; the API itself yields Python
objects rather than requiring a particular downloaded file format. Complete
means all points actually logged and retained by W&B, not unlogged updates.

References: [W&B Run API](https://docs.wandb.ai/models/ref/python/public-api/run)
and [Public API guide](https://docs.wandb.ai/models/track/public-api-guide).
