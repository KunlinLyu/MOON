# CelebA

This experiment jointly predicts the 40 binary attributes in CelebA.

## Dataset

Download CelebA from the [official Google Drive mirror](https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8?resourcekey=0-5BR16BdXnb8hVj6CNHKzLg)
and arrange it as follows:

```text
dataset/
|-- Anno/list_attr_celeba.txt
|-- Eval/list_eval_partition.txt
`-- Img/img_align_celeba/*.jpg
```

## Run

From the repository root:

```bash
bash experiments/celeba/run_muon.sh
```

The reference configuration uses MOON with `lr=1e-3`, weighting learning rate
`1e-4`, `gamma=1e-3`, and seed 42. Results are saved below `save/` and the
launch-script log is written below `trainlogs/`.
