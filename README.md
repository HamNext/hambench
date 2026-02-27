# HamBench

HamBench is the **one-command validation** module in the HamNext ecosystem: given
structures and a model, it runs an end-to-end workflow

`graph (or load graph) -> HamNet inference -> HamKit postprocess -> report`

and produces a traceable validation report.

Dependency direction is fixed by design: `hambench -> hamkit -> hamnet` (see `pyproject.toml`).

## Installation (dev)

From the `HamBench/` directory:

```bash
pip install -e ".[dev]"
```

Cross-repo editable installs (when repos share the same parent directory):

```bash
pip install -e ../hamnet
pip install -e ../hamkit
pip install -e .
```

## Usage

CLI:

```bash
hambench run --structures ./cases --model ./checkpoints/model.ckpt --backend abacus --out ./runs/demo
```

Module form (equivalent):

```bash
python -m hambench run --structures ./cases --model ./checkpoints/model.ckpt --backend abacus --out ./runs/demo
```

Notes:
- v0 commonly assumes `graph_data.npz` already exists (graph generation can be done separately).
- If auto k-path generation is enabled but `seekpath` is missing, HamBench falls back to a minimal
  k-path so the pipeline can still produce a band plot.
