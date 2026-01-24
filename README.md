# GCN-Mamba: A Semantic-Guided Graph Convolutional Network with Mamba State Space Models for Skeleton-Based Action Recognition

## Introduction

Human Action Recognition (HAR) has seen significant advancements with Graph Convolutional Networks (GCNs), which effectively model skeletal motion dynamics. In this work, we propose a novel HAR framework that integrates GCNs with an Adaptive Adjacency Matrix for spatial modeling and the Mamba State Space Model (SSM) for temporal feature extraction. This hybrid approach aims to balance accuracy and efficiency by leveraging the structural expressiveness of GCNs while harnessing the sequential modeling power of Mamba-SSM. We compare our model against ImpSGN, a state-of-the- art Semantic-Guided Network for HAR. Our proposed model delivers nearly identical performance, while achieving a remarkable 75% reduction in the number of parameters, making it a lightweight alternative with competitive performance. Our findings highlight the trade-offs between accuracy and efficiency in HAR models and demonstrate the potential of state-space modeling in skeletal action recognition.



## Framework
![image](https://github.com/microsoft/SGN/blob/master/images/framework.PNG)

Figure 2: Framework of the proposed end-to-end Semantics-Guided Neural Network (SGN). It consists of a joint-level module and a frame-level module. In DR, we learn the dynamics representation of a joint by fusing the position and velocity information of a joint. Two types of semantics, i.e., joint type and frame index, are incorporated into the joint-level module and the frame-level module, respectively. To model the dependencies of joints in the joint-level module, we use three GCN layers. To model the dependencies of frames, we use two CNN layers.

## Prerequisites
The code is built with the following libraries:
- Python 3.6
- [Anaconda](https://www.anaconda.com/)
- [PyTorch](https://pytorch.org/) 1.3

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

```bash
# For the CS setting
python  main.py --network impSGNv2 --train 1 --case 0
# For the CV setting
python  main.py --network impSGNv2 --train 1 --case 1
```

## Testing

- Test the pre-trained models (./results/NTU/SGN/)
```bash
# For the CS setting
python  main.py --network impSGNv2 --train 0 --case 0
# For the CV setting
python  main.py --network impSGNv2 --train 0 --case 1
```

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
