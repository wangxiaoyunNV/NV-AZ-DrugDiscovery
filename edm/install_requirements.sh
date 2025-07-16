#!/bin/bash

echo "Installing EDM requirements..."

# Install OpenBabel via conda first (avoids compilation issues)
echo "Installing OpenBabel via conda..."
conda install -c conda-forge openbabel -y

# Install Python packages via pip
echo "Installing Python packages..."
pip install numpy>=1.24.0
pip install PyYAML>=6.0.0
pip install tqdm>=4.60.0
pip install rdkit>=2023.0.0

# Install PyTorch with CUDA support
echo "Installing PyTorch with CUDA support..."
pip install torch --index-url https://download.pytorch.org/whl/cu121

echo "Installation complete!" 