#!/usr/bin/env python3
"""
EDM Dependencies Installer
Run this script to install all required dependencies for the EDM model.
"""

import subprocess
import sys
import os


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"Installing {description}...")
    try:
        result = subprocess.run(command, shell=True,
                                check=True, capture_output=True, text=True)
        print(f"✓ {description} installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install {description}")
        print(f"Error: {e.stderr}")
        return False


def main():
    print("EDM Dependencies Installer")
    print("=" * 40)

    # Check if conda is available
    try:
        subprocess.run(["conda", "--version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("✗ Conda not found. Please install conda first.")
        sys.exit(1)

    # Install OpenBabel via conda
    if not run_command("conda install -c conda-forge openbabel -y", "OpenBabel"):
        print("Failed to install OpenBabel. Please install manually: conda install -c conda-forge openbabel")

    # Install Python packages
    packages = [
        "numpy>=1.24.0",
        "PyYAML>=6.0.0",
        "tqdm>=4.60.0",
        "rdkit>=2023.0.0",
        "func_timeout==4.3.5",
        "torch",
        "natsort",
        "matplotlib",
        "pandas"
    ]

    for package in packages:
        if not run_command(f"pip install {package}", package):
            print(f"Failed to install {package}")

    # Install PyTorch with CUDA
    if not run_command("pip install torch --index-url https://download.pytorch.org/whl/cu121", "PyTorch with CUDA"):
        print("Failed to install PyTorch. Please install manually.")

    print("\n" + "=" * 40)
    print("Installation complete!")
    print("You can now run the EDM model.")


if __name__ == "__main__":
    main()
