from typing import Tuple
import numpy as np

from cloud2mol import cloud2mol
from openbabel_energy import ForceField, compute_energy


def score(
    xt_pos: np.ndarray, xt_cat: np.ndarray, require_grad: bool = True
) -> Tuple[float, np.ndarray]:
    """
    xt_pos : batch x num_atom x 3
    xt_cat : batch x num_atom x 1
    grad_batch : batch x num_atom x 3
    """
    energy_batch = []
    grad_batch = np.zeros(xt_pos.shape)
    for i, (pos, cat) in enumerate(zip(xt_pos, xt_cat)):
        rdmol, ob_mol, __ = cloud2mol(pos, cat.squeeze(-1), sanitize=False)
        if rdmol:
            energy, grad = compute_energy(ob_mol, require_grad=require_grad)
            energy_batch.append(energy)
            if require_grad:
                grad_batch[i, :, :] = grad
    return energy_batch, grad_batch
