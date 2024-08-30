from typing import Tuple
from typing import List

import numpy as np
from openbabel import openbabel as ob
from openbabel import pybel

# from guidance_plugins.utils.cloud2mol import cloud2mol
from .utils.cloud2mol import cloud2mol


def merge_protein_ligands(protein, ligand, th=5.0, verbose=False):
    lprotein = ob.OBMol(protein)
    lligand = ob.OBMol(ligand)
    ligand_idx_to_protein_idx = {}
    ligand_hs_protein_ids = []
    ligand_non_hs_protein_ids = []

    # sanity check
    if verbose:
        natoms = 0
        for atom in ob.OBMolAtomIter(lprotein):
            natoms = natoms + 1
        print("Protein atoms:", natoms)

    # add Hs
    non_hs_atom_id = [atom.GetId() for atom in ob.OBMolAtomIter(lligand)]
    lligand.AddHydrogens()
    hs_atom_id = [
        atom.GetId()
        for atom in ob.OBMolAtomIter(lligand)
        if atom.GetId() not in non_hs_atom_id
    ]

    # store ligand coordinates
    X = []
    for atom in ob.OBMolAtomIter(lligand):
        X.append((atom.GetX(), atom.GetY(), atom.GetZ()))
    X = np.array(X)

    # combine ligand atom into protein
    for atom in ob.OBMolAtomIter(lligand):
        a = lprotein.NewAtom()
        a.SetAtomicNum(atom.GetAtomicNum())
        a.SetVector(atom.GetX(), atom.GetY(), atom.GetZ())
        ligand_idx_to_protein_idx[atom.GetIdx()] = a.GetIdx()
        if atom.GetId() in hs_atom_id:
            ligand_hs_protein_ids.append(a.GetId())
        else:
            ligand_non_hs_protein_ids.append(a.GetId())
    for bond in ob.OBMolBondIter(lligand):
        ia = ligand_idx_to_protein_idx[bond.GetBeginAtomIdx()]
        oa = ligand_idx_to_protein_idx[bond.GetEndAtomIdx()]
        order = bond.GetBondOrder()
        lprotein.AddBond(ia, oa, order)

    # remove protein atoms too far away from the ligand
    to_remove = []
    for atom in ob.OBMolAtomIter(lprotein):
        x = np.array((atom.GetX(), atom.GetY(), atom.GetZ()))[None]
        D = np.min(np.sum((x - X) ** 2, axis=-1) ** 0.5)
        if D > th:
            to_remove.append(atom)
    for atom in to_remove:
        lprotein.DeleteAtom(atom)

    # clean up pocket by removing isolated atoms
    to_remove = []
    for atom in ob.OBMolAtomIter(lprotein):
        if atom.HighestBondOrder() < 1:
            if atom.GetId() in ligand_hs_protein_ids:
                print("WARNING! Removing Hs from ligand")
            if atom.GetId() in ligand_non_hs_protein_ids:
                print("WARNING! Removing heavy atom from ligand")
            to_remove.append(atom)
    for atom in to_remove:
        lprotein.DeleteAtom(atom)
    return lprotein, ligand_hs_protein_ids, ligand_non_hs_protein_ids


def compute_energy(
    ligand: pybel.Molecule, protein: pybel.Molecule, requires_grad: bool = True, forcefield_name: str = "mmff94"
) -> Tuple[float, np.ndarray]:

    pocket_ligand, ligand_hs_ids, ligand_non_hs_ids = merge_protein_ligands(protein.OBMol, ligand.OBMol)
    
    # Setup the force field
    forcefield = ob.OBForceField.FindForceField(forcefield_name)

    if not forcefield:
        raise ValueError(f"Force field {forcefield_name} not found")

    atom_ids = ligand_hs_ids + ligand_non_hs_ids
    lpocket_ligand = ob.OBMol(pocket_ligand)
    constraints = ob.OBFFConstraints()
    for atom in ob.OBMolAtomIter(lpocket_ligand):
        atom_id = atom.GetId()
        # optimize only atoms in atom_ids
        if atom_id not in atom_ids:
            constraints.AddAtomConstraint(atom.GetIdx())

    setup_status = forcefield.Setup(lpocket_ligand, constraints)
    energy = forcefield.Energy()
    energy_thre = 10**4
    if abs(energy) >= energy_thre:
        energy = np.nan

    if verbose:
        print(setup_status & opt_status)
    return lpocket_ligand


    
    # Assign force field parameters to the molecule
    forcefield.Setup(ob_mol)
    # Calculate the energy
    energy = forcefield.Energy()
    energy_thre = 10**4
    if abs(energy) >= energy_thre:
        energy = np.nan

    n_atom = len(atom_ids)
    gradient = np.zeros((n_atom, 3), dtype=np.float32)
    if ~np.isnan(energy) and requires_grad:
        for atom in atom_ids:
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
    xt_pos: np.ndarray, xt_cat: np.ndarray, protein_path: str, requires_grad: bool = True
) -> Tuple[List[float], np.ndarray]:
    """
    xt_pos : batch x num_atom x 3
    xt_cat : batch x num_atom x 1
    grad_batch : batch x num_atom x 3
    """
    protein = next(pybel.readfile("pdb", protein_path))
    energy_batch = []
    grad_batch = np.zeros(xt_pos.shape)
    for i, (pos, cat) in enumerate(zip(xt_pos, xt_cat)):
        rdmol, ob_mol, __ = cloud2mol(pos, cat.squeeze(-1), sanitize=False)
        if rdmol:
            energy, grad = compute_energy(ob_mol, protein, requires_grad=requires_grad)
            energy_batch.append(energy)
            if require_grad:
                grad_batch[i, :, :] = grad
    return energy_batch, grad_batch
