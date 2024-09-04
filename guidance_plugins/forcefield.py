import torch
from typing import Tuple
from typing import List

import numpy as np
from openbabel import openbabel as ob
from openbabel import pybel

# from guidance_plugins.utils.cloud2mol import cloud2mol
from .utils.cloud2mol import cloud2mol

def compute_energy(
    pybelmol: pybel.Molecule, require_grad: bool = True, forcefield_name: str = "mmff94"
) -> Tuple[float, np.ndarray]:
    # Convert Pybel molecule to OBMol
    ob_mol = pybelmol.OBMol

    # Setup the force field
    forcefield = ob.OBForceField.FindForceField(forcefield_name)

    if not forcefield:
        raise ValueError(f"Force field {forcefield_name} not found")
    
    # Assign force field parameters to the molecule
    forcefield.Setup(ob_mol)
    # Calculate the energy
    energy = forcefield.Energy()
    # energy_thre = 10**4
    energy_thre = np.inf
    if abs(energy) >= energy_thre:
        energy = np.nan
    n_atom = ob_mol.NumAtoms()
    gradient = np.zeros((n_atom, 3))
    if ~np.isnan(energy) and require_grad:
        for i in range(n_atom):
            atom = ob_mol.GetAtom(i + 1)  # OBMol atoms are 1-indexed
            force = forcefield.GetGradient(atom)
            force_xyz = np.array([force.GetX(), force.GetY(), force.GetZ()])
            except_bool = np.logical_or(np.isnan(force_xyz), np.isinf(force_xyz))
            # skip applying energy guidance for the entire molecule if grad contains nan or inf
            if except_bool.any():
                gradient = np.zeros((n_atom, 3))
                break
            else:
                gradient[i, :] = force_xyz
    return energy, gradient


def score(
    xt_pos: np.ndarray, xt_cat: np.ndarray, require_grad: bool = True
) -> Tuple[List[float], np.ndarray]:
    """
    xt_pos : batch x num_atom x 3
    xt_cat : batch x num_atom x 1
    grad_batch : batch x num_atom x 3
    """

    print(f"xt_pos shape: {xt_pos.shape}")
    print(f"xt_cat shape: {xt_cat.shape}")

        # Truncate to 40 atoms
    xt_pos = xt_pos[:, :40, :]
    xt_cat = xt_cat[:, :40]

    print(f"xt_pos shape after truncation: {xt_pos.shape}")
    print(f"xt_cat shape after truncation: {xt_cat.shape}")

#########################
    # n_examples = 1
    # n_atoms = 40
    # num_atoms = 40
    # device = "cuda"

    # xt_pos = (
    #     torch.normal(
    #         torch.zeros(n_examples, n_atoms, 3),
    #         torch.ones(n_examples, n_atoms, 3),
    #     )
    #     .float()
    #     .to(device)
    # )
    # # xt_pos = xt_pos + compute_repulsion_term(xt_pos, n_atoms)
    # xt_pos = xt_pos - xt_pos.mean(axis=-2, keepdims=True)
    # xt_cat = (
    #     torch.randint(1, num_atoms, size=(n_examples, n_atoms, 1)).float().to(device)
    # )
##########################

    energy_batch = []
    grad_batch = np.zeros(xt_pos.shape)
    for i, (pos, cat) in enumerate(zip(xt_pos, xt_cat)):
        # rdmol, ob_mol, __ = cloud2mol(pos, cat.squeeze(-1), sanitize=False)
        rdmol, ob_mol, __ = cloud2mol(pos, cat.squeeze(-1), sanitize=True)
        print(f"rdmol.type: {type(rdmol)}")
        print(f"ob_mol.type: {type(ob_mol)}")
        # ob_mol = "O=C(O)N1[C@@H]2CC[C@H](F)[C@H](NF)[C@@]1(C)[C@](CC2)(C)N"
        print(f"rdmol: {rdmol}")
        # print(f"rdmol.shape: {rdmol.shape}")
        print(f"ob_mol: {ob_mol}")
        # print(f"ob_mol: {ob_mol.shape}")
        if rdmol:
            energy, grad = compute_energy(ob_mol, require_grad=require_grad)
            energy_batch.append(energy)
            if require_grad:
                grad_batch[i, :, :] = grad
    return energy_batch, grad_batch

#### Modified for single molecule NOT batch ####
# def score(
#     xt_pos: np.ndarray, xt_cat: np.ndarray, require_grad: bool = True
# ) -> Tuple[float, np.ndarray]:
#     """
#     Computes the energy and gradients for a single molecule.
#     """
#     # Ensure the inputs are in the expected format
#     if xt_pos.ndim != 2 or xt_pos.shape[1] != 3:
#         raise ValueError("xt_pos should have shape (num_atoms, 3)")
#     if xt_cat.ndim != 1:
#         raise ValueError("xt_cat should have shape (num_atoms,)")

#     # Convert to torch tensors
#     pos = torch.tensor(xt_pos, dtype=torch.float32)
#     cat = torch.tensor(xt_cat, dtype=torch.int64)

#     # Print shapes for debugging
#     print(f"pos shape: {pos.shape}")
#     print(f"cat shape: {cat.shape}")

#     # Convert to molecule
#     rdmol, ob_mol, __ = cloud2mol(pos, cat, sanitize=False)
#     if not rdmol:
#         raise ValueError("Molecule conversion failed")

#     # Debug the molecule objects
#     print(f"rdmol: {rdmol}")
#     print(f"ob_mol: {ob_mol}")

#     # Compute energy and gradients
#     energy, grad = compute_energy(ob_mol, require_grad=require_grad)
    
#     # Print computed values for debugging
#     print(f"energy: {energy}")
#     print(f"grad shape: {grad.shape}")

#     return energy.item(), grad.numpy() if grad is not None else np.zeros((pos.shape[0], 3))