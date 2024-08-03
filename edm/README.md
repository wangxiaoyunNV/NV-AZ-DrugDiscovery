## Installation
Create your conda environment or similar and install openbabel 3.1.0. 

```
$ pip install -r requirements.txt
```

## Generate molecules
```
$ python sample_mols.py --checkpoint checkpoints/model_updates_738999.ckpt --n-molecules 10 --n-atoms 40  --output-dir raw_mols --device cuda
```

## Convert point clouds into SDF files
```
$ python cloud2mol.py raw_mols/10_40.npy molecules_10_atoms_40.sdf
```