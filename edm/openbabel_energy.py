import sys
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


def compute_energy(pybelmol, forcefield_name='mmff94'):
    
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
    
    return energy


if __name__ == '__main__':
    # Example usage
    ligand_fp = sys.argv[1] # Path to SDF FILE 
    pybel_mols = sdf2pybelmols(ligand_fp)
    energys = []
    for mol in pybel_mols:
        energy = compute_energy(mol)
        if energy:
            energys.append(energy)
    print(f"mean energy: {sum(energys)/len(energys):.4f} kcal/mol")
