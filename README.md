# NV-AZ-DrugDiscovery

Official codebase for the paper \_\_\_\_

In this work, we propose a novel method to apply energy guidance solely at inference time to improve generation quality in structure based drug design without the need to retrain the backbone model itself. This modular approach allows researchers to swap out different energy guidance mechanisms as well as backbone models.

We demonstrate this on the MMFF94 energy guidance method and 2 backbone models: EDM and Semlaflow.

## Table of Contents

- [Environment Setup](#environment-setup)
- [Molecular Generation](#molecular-generation)
- [Reproducing Paper Tables](#reproducing-paper-tables)

## Environment Setup

### Prerequisites

- Conda package manager
- CUDA-compatible GPU (recommended for optimal performance)
- Python 3.11

### Quick Setup (Recommended)

1. **Create and activate conda environment:**

```bash
conda create -n edm python=3.11
conda activate edm
```

2. **Install dependencies:**

```bash
python install_dependencies.py
```

### Alternative Installation Methods

#### Method 1: Shell script

```bash
cd edm
chmod +x install_requirements.sh
./install_requirements.sh
```

#### Method 2: Conda environment file

```bash
conda env create -f edm/environment.yml
conda activate edm
```

#### Method 3: Manual installation

```bash
# Install OpenBabel via conda
conda install -c conda-forge openbabel

# Install Python packages
pip install numpy>=1.24.0 PyYAML>=6.0.0 tqdm>=4.60.0 rdkit>=2023.0.0

# Install PyTorch with CUDA support
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install OpenBabel via conda
conda install -c conda-forge openbabel -y
```

## Molecular Generation

The main interface for molecular generation is `molecular_generation.py`, which supports both EDM and SemlaFlow models.

### Basic Usage

```bash
# Generate molecules using EDM model
python molecular_generation.py --model edm --n-samples 10 --n-atoms 30 --use-guidance

# Generate molecules using SemlaFlow model
python molecular_generation.py --model semlaflow --use-guidance

# Generate molecules using both models
python molecular_generation.py --model both --n-samples 10 --n-atoms 30 --use-guidance
```

**Note**: SemlaFlow model doesn't use `--n-samples` or `--n-atoms` parameters. See Semlaflow section.

### Advanced Options

```bash
python molecular_generation.py \
  --model edm \
  --n-samples 100 \
  --n-atoms 40 \
  --use-guidance \
  --beta 10.0 \
  --guidance-time 200 \
  --protein-path edm/dataset/pdbbind/5zcu \
  --output-dir generated_molecules
```

### Parameters

- `--model`: Choose model type (`edm`, `semlaflow`, or `both`)
- `--n-samples`: Number of molecules to generate (default: 10)
- `--n-atoms`: Number of atoms per molecule (default: 30)
- `--use-guidance`: Enable energy guidance during generation
- `--beta`: Beta parameter for guidance (default: 10.0)
- `--guidance-time`: Guidance time parameter (default: 200)
- `--protein-path`: Path to protein for conditional generation
- `--output-dir`: Output directory for generated molecules

### Direct Model Usage

#### EDM Model

```bash
# Basic generation
cd edm
python sample_mols.py \
  --checkpoint checkpoints/model_updates_738999.ckpt \
  --n-molecules 10 \
  --n-atoms 40 \
  --output-dir raw_mols \
  --device cuda

# With energy guidance
python sample_mols.py \
  --checkpoint checkpoints/model_updates_738999.ckpt \
  --n-molecules 10 \
  --n-atoms 40 \
  --output-dir raw_mols \
  --beta 10 \
  --start_t 200 \
  --device cuda \
  --x0-guidance

# Conditional generation (protein pockets)
python conditional_sample_mols.py \
  --checkpoint checkpoints/conditional_model_updates_487_epochs.ckpt \
  --protein dataset/pdbbind/5zcu \
  --n-molecules 10 \
  --n-atoms 30 \
  --output-dir raw_mols \
  --beta=10 \
  --guidance-time=200 \
  --device cuda \
  --x0-guidance
```

**Note**: EDM's `conditional_sample_mols.py` requires user input for number of molecules to generate and atom count per molecule.

**EDM Command Line Parameters:**

**Unconditional Generation (`sample_mols.py`):**

- `--checkpoint`: Path to model checkpoint file
- `--device`: Device to use ("cpu" or "cuda", default: "cpu")
- `--n-molecules`: Number of molecules to generate (default: 100)
- `--n-atoms`: Number of atoms per molecule (default: None, must be specified)
- `--steps`: Number of diffusion steps (default: 1000)
- `--output-dir`: Output directory for generated molecules
- `--beta`: Guidance strength parameter (default: 0, no guidance)
- `--start_t`: Step to start guidance (default: 0)
- `--patience`: Early stopping patience (default: 0)
- `--x0-guidance`: Enable x0 guidance (default: False)

**Conditional Generation (`conditional_sample_mols.py`):**

- `--checkpoint`: Path to model checkpoint file
- `--device`: Device to use ("cpu" or "cuda", default: "cpu")
- `--protein`: Path to protein directory for conditional generation
- `--n-molecules`: Number of molecules to generate (default: 100)
- `--n-atoms`: Number of atoms per molecule (default: None, must be specified)
- `--steps`: Number of diffusion steps (default: 1000)
- `--output-dir`: Output directory for generated molecules
- `--beta`: Guidance strength parameter (default: "auto")
- `--guidance-time`: Step to start guidance (default: 0)
- `--x0-guidance`: Enable x0 guidance (default: False)
- `--xt`: Path to previous trajectory file (optional)

#### SemlaFlow Model

```bash
cd semlaflow
python conditional_generate_guidance.py \
  checkpoints/ \
  cache/ \
  generated_molecules \
  0 \
  1
```

**Note**: SemlaFlow's `conditional_generate_guidance.py` uses positional arguments and has **fixed generation parameters**:

- Attempts to generate **128 molecules per protein** (not configurable)
- Atom count per molecule is automatically determined from the native ligand size in the dataset (capped at 128 atoms max)
- Processes multiple proteins from the dataset automatically
- Output count varies: Typically 80-90% of generated molecules pass validation (around 100-115 molecules per protein)

The command line parameters are:

- `checkpoint`: Path to model checkpoints
- `proteins_path`: Path to protein data (usually `cache/`)
- `output_path`: Directory to save generated molecules
- `gpu_id`: GPU ID to use (0 for single GPU)
- `num_gpus`: Number of GPUs (1 for single GPU)

### Converting Point Clouds to SDF Files

```bash
cd edm
python src/guidance_plugins/utils/cloud2mol.py \
  raw_mols/10_40_000.npy \
  molecules_10_atoms_40.sdf
```

## Reproducing Paper Tables

To reproduce the tables from the paper using generated molecules:

1. **Generate molecules** using the methods above
2. **Run the table generation script:**

Or:

1. download results and put them in paper_results folder
2. download lables and put them in pdb_dir folder
3. **Run the table generation script:**

```bash
python generate_paper_tables.py paper_results pdb_dir
```

This script will:

- Read generated molecular structures
- Calculate various molecular properties and metrics
- Generate tables with the same format as the paper
- Provide evaluation metrics including Vina scores, QED, and other molecular properties

### Evaluation Metrics

The evaluation includes:

- **QED**: Quantitative Estimate of Drug-likeness
- **PBR**: PoseBusters
- **BNC**: Better than Native Count
- **Strain Energy**: MMFF forcefield energies
- **Vina Score**: Atom counts, bond lengths, etc.
- **Glide Score**: Atom counts, bond lengths, etc.
