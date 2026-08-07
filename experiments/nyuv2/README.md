# NYUv2

This experiment jointly performs three dense-prediction tasks on NYUv2:

- 13-class semantic segmentation;
- monocular depth estimation;
- surface-normal prediction.

The default model is MTAN with a SegNet backbone. A standard SegNet variant is
also available through `--model=segnet`.

## Dataset

Download the preprocessed NYUv2 data from the [dataset mirror](https://www.dropbox.com/scl/fo/p7n54hqfpfyc6fe6n62qk/AKVb28ZmgDiGdRMNkX5WJvo?rlkey=hcf31bdrezqjih36oi8usjait&e=1&dl=0)
and arrange it as follows:

```text
dataset/
|-- train/
|   |-- image/*.npy
|   |-- label/*.npy
|   |-- depth/*.npy
|   `-- normal/*.npy
`-- val/
    |-- image/*.npy
    |-- label/*.npy
    |-- depth/*.npy
    `-- normal/*.npy
```

Files in each subdirectory must use matching zero-based integer names such as
`0.npy`, `1.npy`, and so on. Use `--data-path` to select a different dataset
root.

## Run

From the repository root:

```bash
bash experiments/nyuv2/run_muon.sh
```

The reference launch configuration uses MOON with `lr=1e-3`, weighting learning
rate `1e-5`, `gamma=1e-3`, seed 42, the MTAN model, and data augmentation.
The script runs in the background, writes its console log to
`trainlogs/moon_1e-3_1e-5_1e-3.log`, and saves statistics below `save/`.

For a foreground run or custom options:

```bash
cd experiments/nyuv2
python trainer_muon.py \
  --method=moon \
  --lr=1e-3 \
  --method-params-lr=1e-5 \
  --gamma=1e-3 \
  --seed=42 \
  --model=mtan \
  --apply-augmentation=True
```

Optional Weights & Biases logging is enabled with `--wandb_project` and,
optionally, `--wandb_entity`.
