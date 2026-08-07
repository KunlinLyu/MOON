# MultiMNIST

This experiment uses a vision transformer to predict the left and right digits
in each MultiMNIST image.

## Dataset

Generate or obtain the data using the [MultiMNIST source project](https://github.com/vndee/multi-mnist),
then arrange it as follows:

```text
dataset/
|-- train/
|   |-- 2/*.png
|   `-- labels.csv
`-- test/
    |-- 2/*.png
    `-- labels.csv
```

Each CSV row must have the form `image_name,two_digit_label`, for example
`0.png,21` for left label 2 and right label 1. The dataset is intentionally not
stored in this Git repository.

## Run

From the repository root:

```bash
bash experiments/multimnist/run_muon_vit.sh
```

The reference configuration uses MOON with `lr=1e-3`, weighting learning rate
`1e-4`, `gamma=1e-3`, and seed 42. Results are saved below `save/` and the
launch-script log is written to `trainlogs/moon.log`.
