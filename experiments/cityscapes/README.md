# Cityscapes

This experiment performs semantic segmentation and depth estimation on the
preprocessed Cityscapes multi-task dataset.

## Dataset

Download the preprocessed data from the [dataset mirror](https://www.dropbox.com/scl/fo/x2i67p14fxy3d3178i8ln/AGZHvvk82ayNbcBHp-N0JXg?rlkey=ebhrpay2cgqnr0ew5vmti2diy&e=1&dl=0)
and arrange it as follows:

```text
dataset/
|-- train/
|   |-- image/*.npy
|   |-- label_7/*.npy
|   `-- depth/*.npy
`-- val/
    |-- image/*.npy
    |-- label_7/*.npy
    `-- depth/*.npy
```

## Run

From the repository root:

```bash
bash experiments/cityscapes/run_muon.sh
```

The reference configuration uses MOON with `lr=1e-4`, weighting learning rate
`1e-4`, `gamma=0.05`, and seed 42. Results are saved below `save/` and the
launch-script log is written below `trainlogs/`.
