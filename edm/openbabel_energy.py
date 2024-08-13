import sys
import numpy as np
from openbabel import openbabel as ob
from openbabel import pybel


def sdf2pybelmols(ligand_path):
    obconversion = ob.OBConversion()
    obconversion.SetInFormat("sdf")

    obmol = ob.OBMol()
    mols = []
    notatend = obconversion.ReadFile(obmol, ligand_path)
    while notatend:
        mol = pybel.Molecule(obmol)
        # remove hs if needed
        # mol.removeh()
        mols.append(mol)
        obmol = ob.OBMol()
        notatend = obconversion.Read(obmol)
    return mols

def compute_energy(pybelmol, require_grad = True, forcefield_name='mmff94'):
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
    energy_thre = 10**4
    if abs(energy) >= energy_thre:
        energy = np.nan
    n_atom = ob_mol.NumAtoms()
    gradient = np.zeros((n_atom, 3))
    if ~np.isnan(energy) and require_grad:
        for i in range(n_atom):
            atom = ob_mol.GetAtom(i + 1)  # OBMol atoms are 1-indexed
            force = forcefield.GetGradient(atom)
            force_xyz = np.array([force.GetX(), force.GetY(), force.GetZ()])
            except_bool = np.logical_or(np.isnan(force_xyz),np.isinf(force_xyz))
            # skip applying energy guidance for the entire molecule if grad contains nan or inf
            if except_bool.any():
                gradient = np.zeros((n_atom, 3))
                break
            else:
                gradient[i,:] = force_xyz
    return energy, gradient


if __name__ == '__main__':
    # Example usage
    ligand_fp = sys.argv[1] # Path to SDF FILE 
    pybel_mols = sdf2pybelmols(ligand_fp)
    energys = []
    for mol in pybel_mols:
        energy, _ = compute_energy(mol, require_grad = False)
        if energy:
            energys.append(energy)
    print(f"mean energy: {sum(energys)/len(energys):.4f} kcal/mol")
