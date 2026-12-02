# GCN-Mamba: A Semantic-Guided Graph Convolutional Network with Mamba State Space Models for Skeleton-Based Action Recognition

## Introduction

Human Action Recognition (HAR) has seen significant advancements with Graph Convolutional Networks (GCNs), which effectively model skeletal motion dynamics. In this work, we propose a novel HAR framework that integrates GCNs with an Adaptive Adjacency Matrix for spatial modeling and the Mamba State Space Model (SSM) for temporal feature extraction. This hybrid approach aims to balance accuracy and efficiency by leveraging the structural expressiveness of GCNs while harnessing the sequential modeling power of Mamba-SSM. We compare our model against ImpSGN, a state-of-the- art Semantic-Guided Network for HAR. Our proposed model delivers nearly identical performance, while achieving a remarkable 75% reduction in the number of parameters, making it a lightweight alternative with competitive performance. Our findings highlight the trade-offs between accuracy and efficiency in HAR models and demonstrate the potential of state-space modeling in skeletal action recognition.




## Framework
![GCN-Mamba Framework](images/framework.PNG)

Fig. 1: Architecture of the proposed end-to-end GCN-Mamba model, featuring a single stream composed of multiple spatio- temporal GCN-Mamba blocks. The Embed module captures joint dynamics by combining positional (Pos) and velocity (Vel) information. 

## Prerequisites
The model uses CUDA-enabled [PyTorch](https://pytorch.org/), NumPy, and the Mamba 1 `Mamba` class from `mamba_ssm`. For the acceptance commands below, use a working CUDA environment with `mamba_ssm` and `causal_conv1d` built for its PyTorch and CUDA versions. The SGN H5 path also needs `h5py`, and generating H5 from raw skeletons needs `scikit-learn`.

## Data Preparation

We used the same data processing as SGN project. 
We use the dataset of NTU60 RGB+D as an example for description. We need to first dowload the [NTU-RGB+D](https://github.com/shahroudy/NTURGB-D) dataset.

- Extract the dataset to ./data/ntu/nturgb+d_skeletons/
- Process the data
```bash
 cd ./data/ntu
 # Get skeleton of each performer
 python get_raw_skes_data.py
 # Remove the bad skeleton 
 python get_raw_denoised_data.py
 # Transform the skeleton to the center of the first frame
 python seq_transformation.py
```


## Training

Use `main_Mamba.py --case 0` for NTU60 X-Sub and `main_Mamba.py --case 1` for X-View. The checkout defaults are 20 sampled steps, 160 epochs, batch size 32, and LR drops after epochs 80, 110, and 130. The historical NTU60 X-Sub log at batch size 64 used the same epoch count and LR schedule. Section IV-B of the paper reports 140 epochs, batch size 64, and LR drops at 60, 100, and 120.

## Testing

`--train 0` expects a checkpoint at `./results/NTU/GCN_Mamba/0_best.pth` for X-Sub. To evaluate a checkpoint with verified provenance, pass its path explicitly. Testing uses five independently sampled clips per sequence and averages their logits.

```bash
python main_Mamba.py --train 0 --case 0 --seg 20 --checkpoint /path/to/0_best.pth
```

## AutoDL acceptance with CTR-GCN NTU60 X-Sub

Run from the updated repository root. The adapter reads the original NPZ in place, pairing each coordinate row with its stored label. It checks split sizes of 40,091 and 16,487, one-hot encoding, and the official per-class counts in each split. The audit reports label order separately. Verifying individual subject membership requires sample IDs or a generation manifest. The coordinates occupy about 9.5 GiB of host RAM before worker and process overhead. The smoke check runs one optimizer update and one five-view test batch.

```bash
PY=/root/autodl-tmp/venv-ctr-infer/bin/python
NPZ=/root/autodl-tmp/ntu60/ntu/NTU60_CS.npz
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0
RUN=$(mktemp -d /root/autodl-tmp/gcn-mamba-check.XXXXXX)
set -o pipefail

"$PY" -u reproduce_ntu60.py audit --data-path "$NPZ" | tee "$RUN/audit.log"
"$PY" -u reproduce_ntu60.py smoke --data-path "$NPZ" --batch-size 2 --workers 0 \
  --checkpoint "$RUN/smoke.pth" | tee "$RUN/smoke.log"
"$PY" -u reproduce_ntu60.py bench --data-path "$NPZ" --batch-size 64 --workers 4 \
  --warmup 20 --batches 100 | tee "$RUN/bench-bs64.log"
```

Successful commands print `DATA_OK`, `SMOKE_OK`, and `BENCH_OK`, respectively. `BENCH_OK` measures warm training steps including data-loader wait and optimizer updates. It reports GPU allocator peaks for the measured window. The initial NPZ read is reported separately as `load_seconds`. The train-only estimate multiplies seconds per batch by steps per epoch and epoch count. Add validation time for each epoch, plus startup, checkpoints and final five-view testing, to estimate total wall time.

An export with 40,320 training and 16,560 test rows includes the 302 sequences on the official missing-skeleton list. The adapter accepts an export of this size when the missing rows are all-zero placeholders and their per-split counts and per-class counts match the list. Filtering is in memory. If the export cannot be filtered this way and you have the raw NTU60 skeleton directory, build a separate NPZ with the bundled SGN preprocessing and official sample IDs. The build needs about 10 GiB of free disk space and reads one skeleton at a time.

```bash
"$PY" -u prepare_ntu60_cs.py \
  --raw-dir /root/autodl-tmp/ntu60/nturgbd_raw/nturgb+d_skeletons \
  --output /root/autodl-tmp/ntu60/ntu/NTU60_CS_sgn_filtered.npz
```

Set `NPZ` to the generated path and rerun the acceptance commands. The audit checks the stored sample IDs against the official split.

## Reference

This repository holds the code for the following paper:

[GCN-Mamba: A Semantic-Guided Graph Convolutional Network with Mamba State Space Models for Skeleton-Based Action Recognition](https://github.com/acvai/GCN-Mamba). JAIT, 2026.

If you find our paper and repo useful, please cite our paper. Thanks!

```
@inproceedings{zhang2020semantics,
  title={GCN-Mamba: A Semantic-Guided Graph Convolutional Network with Mamba State Space Models for Skeleton-Based Action Recognition},
  author={Amine, Mansouri et al.},
  booktitle={JAIT Journal},
  year={2026},
}

```
## Contributing

This project welcomes contributions and suggestions. 
