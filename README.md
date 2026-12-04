# PCG-FG

Official implementation of **PCG-FG**, a target-aware molecular generation framework for core-constrained fragment growing.

## 1. Overview

PCG-FG is a structure-based molecular generation framework that integrates three-dimensional protein–ligand pocket information with autoregressive molecular fragment generation.

The framework aims to generate chemically valid molecular extensions while preserving a predefined molecular core and improving spatial compatibility with the target protein pocket.

The proposed framework consists of two main stages:

- **Stage I – Supervised Pretraining:** Learns chemically valid fragment-generation behavior from core–growth–target triplets.
- **Stage II – Reinforcement Learning:** Refines the pretrained generation policy through multi-objective rewards, including chemical properties and steric compatibility.

The framework adopts an SE(3)-equivariant graph encoder to represent the three-dimensional molecular environment and a recurrent decoder to generate molecular extensions in SMILES format.

## 2. Framework

The overall workflow of PCG-FG consists of four major components:

1. **Dataset Preparation:** Construct target–core–growth triplets from the CrossDocked2020 dataset.
2. **Equivariant Graph Encoding:** Extract geometric and interaction-aware representations of the protein–ligand environment.
3. **Autoregressive Fragment Generation:** Generate molecular extensions conditioned on the conserved core and protein pocket.
4. **Reinforcement Learning Optimization:** Optimize molecular generation using chemical and spatial compatibility rewards.

### Two-Stage Training Strategy

**Stage I: Supervised Pretraining**

The model is trained on core–growth–target triplets to learn chemically valid molecular extension patterns.

**Stage II: Reinforcement Learning**

The pretrained generator is further optimized using policy-gradient reinforcement learning. The reward function incorporates molecular validity, physicochemical properties, and steric compatibility constraints.

## 3. Dataset

PCG-FG uses the CrossDocked2020 dataset for structure-based molecular generation.

After data processing and triplet construction, the processed dataset contains **45,806 target–core–growth triplets**.

Each triplet consists of:

- **Target:** Three-dimensional protein pocket information.
- **Core:** Conserved molecular scaffold.
- **Growth:** Molecular extension fragment attached to the conserved core.

The dataset is divided into training, validation, and test subsets at the molecule level to reduce molecular overlap between different subsets.

### Dataset Source

CrossDocked2020:

https://bits.csb.pitt.edu/files/crossdock2020/

Please obtain the original dataset from its official source and follow the applicable data usage terms.

## 4. Repository Structure

```text
PCG-FG/
│
├── data_preparation/
│   ├── build_triplets.py
│   ├── validate_triplets.py
│   ├── split_triplets.py
│   └── prepare_generation_data.py
│
├── models/
│   ├── train_crossdock_final.py
│   └── train_rl_v5.py
│
├── generation/
│   ├── run_generation_final.py
│   └── run_generation_final_test100.py
│
├── evaluation/
│   └── evaluate_3d_clash_v3.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

## 5. Environment Setup

The implementation was developed using Python and PyTorch.

A recommended environment configuration is:

- Python 3.11
- PyTorch 2.5.1
- CUDA-compatible GPU
- PyTorch Geometric
- RDKit
- NumPy
- SciPy
- Pandas
- Matplotlib

Create the Conda environment:

```bash
conda create -n pcg_fg python=3.11 -y
conda activate pcg_fg
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Please ensure that PyTorch, CUDA, and PyTorch Geometric versions are compatible with your hardware and software environment.

## 6. Data Preparation

The data preparation pipeline includes:

1. Processing protein–ligand complexes.
2. Extracting conserved molecular cores and extension fragments.
3. Constructing target–core–growth triplets.
4. Validating molecular structures and fragment connectivity.
5. Splitting the dataset at the molecule level.
6. Preparing model-ready training samples.

The corresponding scripts are provided in `data_preparation/`.

## 7. Model Training

### Stage I: Supervised Pretraining

The supervised generation model can be trained using:

```bash
python train_crossdock_final.py
```

The training stage learns to generate molecular extensions conditioned on the protein pocket and conserved core.

### Stage II: Reinforcement Learning

The pretrained model is further optimized through reinforcement learning:

```bash
python train_rl_v5.py
```

The reinforcement learning stage incorporates multi-objective molecular optimization, including:

- Chemical validity
- Physicochemical properties
- Steric clash constraints
- Molecular generation rewards

The trained checkpoints are saved for subsequent molecular generation and evaluation.

Note: Please refer to the corresponding training scripts for the exact command-line arguments and configuration settings.

## 8. Molecular Generation

Generate molecular extensions using a trained checkpoint:

```bash
python run_generation_final.py \
    --data data/processed_full_45806 \
    --checkpoint runs/crossdock_full_45806/rl_v5/best.pt \
    --out generation_results \
    --split test \
    --count 100 \
    --n-per-core 20 \
    --batch-size 16 \
    --max-length 120 \
    --temperature 0.8 \
    --seed 42 \
    --device cuda
```

The generated molecular extensions are assembled with their corresponding conserved cores to reconstruct complete molecules.


