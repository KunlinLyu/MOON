# QM9 Quantum Chemistry

This experiment jointly predicts 11 molecular properties from the QM9 dataset.

## Dataset

No manual download is required. PyTorch Geometric downloads and processes QM9
under `dataset/` on the first run. The directory is ignored by Git.

## Run

From the repository root:

```bash
bash experiments/quantum_chemistry/run_muon.sh
```

The reference configuration uses MOON with `lr=1e-3`, weighting learning rate
`1e-4`, `gamma=1e-5`, target scaling enabled, and seed 42. Results are saved
below `save/` and the launch-script log is written below `trainlogs/`.
