# MOON Multi-Task Learning Experiments

This repository contains the research code for the MOON multi-task learning
experiments. It combines the shared weighting methods with the available
experiment implementations in one installable Python package.

## Included experiments

| Experiment | Tasks | Entry point | Status |
| --- | --- | --- | --- |
| MultiMNIST | Left- and right-digit classification with a ViT | `experiments/multimnist/trainer_muon_vit.py` | Runnable after adding the dataset |
| CelebA | 40 binary facial-attribute tasks | `experiments/celeba/trainer_muon.py` | Runnable after adding the dataset |
| Cityscapes | Semantic segmentation and depth estimation | `experiments/cityscapes/trainer_muon.py` | Runnable after adding the preprocessed dataset |
| QM9 | 11 quantum-chemistry regression tasks | `experiments/quantum_chemistry/trainer_muon.py` | Dataset downloads automatically |
| NYUv2 | Semantic segmentation, depth estimation, and surface-normal prediction | `experiments/nyuv2/trainer_muon.py` | Runnable after adding the preprocessed dataset |

The shared multi-task weighting implementations are in `methods/`. Each
runnable experiment has its own model, data loader, Muon optimizer wrapper,
trainer, launch script, and README.

## Repository layout

```text
.
|-- experiments/
|   |-- celeba/
|   |-- cityscapes/
|   |-- multimnist/
|   |-- nyuv2/
|   |-- quantum_chemistry/
|   `-- utils.py
|-- methods/
|   |-- min_norm_solvers.py
|   `-- weight_methods.py
|-- requirements.txt
|-- setup.py
`-- THIRD_PARTY_NOTICES.txt
```

Datasets, checkpoints, logs, and generated statistics are intentionally not
tracked by Git.

## Environment

The reference environment follows the original FAMO experimental setup:

- Linux or another environment with Bash
- Python 3.9.7
- CUDA 11.3
- PyTorch 1.12.1
- torchvision 0.13.1
- torchaudio 0.12.1

An NVIDIA GPU is recommended. The trainers fall back to CPU when CUDA is not
available, but full experiments will be substantially slower.

## Installation

From the repository root:

```bash
conda create -n moon-mtl python=3.9.7 -y
conda activate moon-mtl

pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113
pip install -e . --no-deps
```

For a CPU-only environment, install the appropriate PyTorch 1.12.1 wheels for
your platform before running `pip install -e . --no-deps`.

## Datasets

Place datasets below their respective experiment directories:

```text
experiments/<experiment>/dataset/
```

Detailed layouts and source links are documented in the experiment READMEs:

- [MultiMNIST](experiments/multimnist/README.md)
- [CelebA](experiments/celeba/README.md)
- [Cityscapes](experiments/cityscapes/README.md)
- [QM9](experiments/quantum_chemistry/README.md)
- [NYUv2 reference](experiments/nyuv2/README.md)

You can override the default dataset location with `--data-path`.

## Running the reference MOON experiments

Each launch script changes to its own directory, creates `save/` and
`trainlogs/`, and starts the trainer in the background.

```bash
bash experiments/multimnist/run_muon_vit.sh
bash experiments/celeba/run_muon.sh
bash experiments/cityscapes/run_muon.sh
bash experiments/nyuv2/run_muon.sh
bash experiments/quantum_chemistry/run_muon.sh
```

To run in the foreground or override an option, invoke a trainer directly from
its experiment directory. For example:

```bash
cd experiments/multimnist
python trainer_muon_vit.py \
  --method=moon \
  --lr=1e-3 \
  --method-params-lr=1e-4 \
  --gamma=1e-3 \
  --seed=42
```

Common options include `--data-path`, `--gpu`, `--seed`, `--n-epochs`,
`--batch-size`, `--method`, `--lr`, `--method-params-lr`, and `--gamma`.
Run a trainer with `--help` for the complete experiment-specific interface.

Experiment statistics are written to `experiments/<experiment>/save/` and
console logs from the launch scripts are written to
`experiments/<experiment>/trainlogs/`.

## Reproducibility notes

- The launch scripts use seed 42; every trainer also accepts `--seed`.
- Dependency versions are pinned in `requirements.txt`.
- Weights & Biases logging is disabled unless a trainer is given a project.
- QM9 is downloaded and processed by PyTorch Geometric on first use.

## Third-party software

Parts of this repository are adapted from FAMO. See
`THIRD_PARTY_NOTICES.txt` for the applicable MIT license and attribution.
