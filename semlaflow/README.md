```python
python conditional_generate_guidance.py checkpoints Datasets/PDBBind generated_ligands 0 1
python conditional_generate_guidance.py checkpoints DataLICENSE
```
0 is the gpu ID
1 is the number of gpus

To run on N gpus, run N process replacing 0 with i in {0,...,N-1} and 1 with N
