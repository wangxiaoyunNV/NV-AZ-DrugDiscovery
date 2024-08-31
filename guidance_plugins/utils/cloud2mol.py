import numpy as np
import sys
from typing import Tuple
from typing import Union

from func_timeout import func_timeout
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

from openbabel import openbabel as ob
from openbabel import pybel


RDLogger.DisableLog("rdApp.*")
pybel.ob.obErrorLog.StopLogging()


# def cloud2mol(
#     coords: np.ndarray,
#     types: np.ndarray,
#     bond_timeout: float = 5.0,
#     validate_energy: bool = True,
#     sanitize: bool = True,
# ) -> Tuple[Union[Chem.Mol, None], pybel.Molecule, Union[float, None]]:
#     """Convert 3D coordinates and atom types to an RDKit Mol object

#     This will attempt to infer the bonds from the coordinates and types.
#     If that is not possible None is returned.

#     Args:
#         coords (np.ndarray): Coordinate tensor, shape [num_atoms, 3]
#         types (np.ndarray): Atom types tensor, shape [num_atoms]
#         bond_timeout (float): Timeout for Open Babel default
#                               bond inference algorithm.
#         validate_energy (bool): Add extra check. The compound is valid if
#                                 RDKit is able to initialize the FF
#         sanitize (bool): toggle rdkit sanitization

#     Returns:
#         rdkit.Chem.Mol: RDKit molecule object with one conformer,
#                         or a None object if a mol could not be generated
#     """
#     _pt = Chem.GetPeriodicTable()
#     coord_strs = ["\t".join([f"{c:.6f}" for c in cs]) for cs in coords.tolist()]
#     atom_symbols = [_pt.GetElementSymbol(int(atomic)) for atomic in types.tolist()]
#     xyz_str_header = f"{str(coords.shape[0])}\n\n"
#     xyz_strs = [
#         f"{str(atom)}\t{coord_str}" for coord_str, atom in zip(coord_strs, atom_symbols)
#     ]
#     xyz_str = xyz_str_header + "\n".join(xyz_strs)

#     energy = np.inf
#     try:
#         mol = pybel.readstring("xyz", xyz_str)
#         mol_b = func_timeout(bond_timeout, _infer_bonds_, args=(mol,))
#         mol_str = mol_b.write("mol")
#         rdkit_mol = Chem.MolFromMolBlock(mol_str, removeHs=False, sanitize=sanitize)

#         sanity_check_mol = Chem.MolFromSmiles(Chem.MolToSmiles(rdkit_mol))
#         if sanity_check_mol is None:
#             rdkit_mol = None

#         rdkit_mol.UpdatePropertyCache(strict=False)
#         Chem.GetSSSR(rdkit_mol)

#         if validate_energy:
#             ff_props = AllChem.MMFFGetMoleculeProperties(rdkit_mol)
#             ff = AllChem.MMFFGetMoleculeForceField(rdkit_mol, ff_props)
#             energy = ff.CalcEnergy()
#     except BaseException as err:
#         rdkit_mol = None
#     return rdkit_mol, mol_b, energy

def cloud2mol(
    coords: np.ndarray,
    types: np.ndarray,
    bond_timeout: float = 50.0,
    validate_energy: bool = True,
    sanitize: bool = True,
) -> Tuple[Union[Chem.Mol, None], pybel.Molecule, Union[float, None]]:
    """Convert 3D coordinates and atom types to an RDKit Mol object

    This will attempt to infer the bonds from the coordinates and types.
    If that is not possible None is returned.

    Args:
        coords (np.ndarray): Coordinate tensor, shape [num_atoms, 3]
        types (np.ndarray): Atom types tensor, shape [num_atoms]
        bond_timeout (float): Timeout for Open Babel default
                              bond inference algorithm.
        validate_energy (bool): Add extra check. The compound is valid if
                                RDKit is able to initialize the FF
        sanitize (bool): toggle rdkit sanitization

    Returns:
        Tuple[Union[Chem.Mol, None], pybel.Molecule, Union[float, None]]:
            RDKit molecule object with one conformer,
            or a None object if a mol could not be generated
            and a Pybel molecule object
            and the computed energy or None if validation failed
    """
    _pt = Chem.GetPeriodicTable()

    # Convert arrays to lists for easier processing
    try:
        coord_strs = ["\t".join([f"{c:.6f}" for c in cs]) for cs in coords.tolist()]
        atom_symbols = [_pt.GetElementSymbol(int(atomic)) for atomic in types.tolist()]
    except Exception as e:
        print(f"Error converting coordinates or types: {e}")
        return None, None, None

    # Construct the XYZ string
    xyz_str_header = f"{str(len(coords))}\n\n"
    xyz_strs = [
        f"{atom}\t{coord_str}" for coord_str, atom in zip(coord_strs, atom_symbols)
    ]
    xyz_str = xyz_str_header + "\n".join(xyz_strs)
    
    print(f"XYZ String:\n{xyz_str}")

    # Find the index of the first occurrence of *
    first_star_index = xyz_str.find('*')

    # Truncate the string if * is found
    if first_star_index != -1:
        xyz_str = xyz_str[:first_star_index]

        # Split the truncated string into lines
        truncated_lines = xyz_str.splitlines()

        # Remove the first two lines (header) since you want to override it
        truncated_lines = truncated_lines[2:]

        # Recalculate the number of atoms after truncation
        # This is done by counting the number of lines left after removing the header
        num_atoms_after_truncation = len(truncated_lines)

        # Construct the header with the updated number of atoms
        xyz_str_header = f"{str(num_atoms_after_truncation)}\n\n"

        # Override xyz_str with the new header and remaining lines
        xyz_str = xyz_str_header + "\n".join(truncated_lines)
        print(f"Truncated XYZ String:\n{xyz_str}")

    energy = np.inf
    try:
        print(f"got to here")
        # Create Pybel molecule from XYZ string
        mol = pybel.readstring("xyz", xyz_str)
        print(f"got to here2")
        print(f"Pybel Molecule: {mol}")
        
        # # Infer bonds using a timeout
        # mol_b = func_timeout(bond_timeout, _infer_bonds_, args=(mol,))
        # print(f"Inferred Bonds: {mol_b}")

        # # Convert to RDKit molecule
        # mol_str = mol_b.write("mol")
        mol_str = mol.write("mol")
        print(f"mol_str: {mol_str}")
        # rdkit_mol = Chem.MolFromMolBlock(mol_str, removeHs=False, sanitize=sanitize)
        rdkit_mol = Chem.MolFromMolBlock(mol_str, removeHs=True, sanitize=sanitize)
        print(f"RDKit Molecule: {rdkit_mol}")

        # Perform a sanity check
        # sanity_check_mol = Chem.MolFromSmiles(Chem.MolToSmiles(rdkit_mol))
        # sanity_check_mol = Chem.MolFromSmiles(Chem.MolToSmiles(rdkit_mol,canonical=True))       
        sanity_check_mol = rdkit_mol
        if sanity_check_mol is None:
            print("Sanity check failed")
            rdkit_mol = None
        else:
            print(f"Sanity Check Mol: {sanity_check_mol}")

        if rdkit_mol:
            rdkit_mol.UpdatePropertyCache(strict=False)
            print(f"rdkit_mol1: {rdkit_mol}")
            Chem.GetSSSR(rdkit_mol)
            print(f"rdkit_mol2: {rdkit_mol}")

            if validate_energy:
                print(f"got to here")
                # ff_props = AllChem.MMFFGetMoleculeProperties(rdkit_mol)
                ff_props = AllChem.MMFFGetMoleculeProperties(rdkit_mol, mmffVariant="MMFF94s", mmffVerbosity=2)
                print(f"ff_props: {ff_props}")
                ff = AllChem.MMFFGetMoleculeForceField(rdkit_mol, ff_props)
                print(f"ff: {ff}")
                energy = ff.CalcEnergy()
                print(f"Energy: {energy}")
        else:
            print("RDKit molecule creation failed")
            energy = np.nan

    except Exception as e:
        print(f"Exception during molecule conversion: {e}")
        rdkit_mol = None
        energy = np.nan

    print(f"rdkit_mol3: {rdkit_mol}")

    return rdkit_mol, mol, energy


def _infer_bonds_(mol: pybel.Molecule) -> pybel.Molecule:
    obmol = mol.OBMol

    obmol.ConnectTheDots()
    ob.OBAromaticTyper().AssignAromaticFlags(obmol)
    obmol.PerceiveBondOrders()

    for atom in ob.OBMolAtomIter(obmol):
        if atom.GetAtomicNum() == 7:  # fix N charge
            atom.SetFormalCharge(atom.GetExplicitValence() - 3)
        elif atom.GetAtomicNum() == 8:  # fix O charge
            atom.SetFormalCharge(atom.GetExplicitValence() - 2)

    pybmol = pybel.Molecule(obmol)
    return pybmol


if __name__ == "__main__":
    point_clouds = np.load(sys.argv[1])

    writer = Chem.SDWriter(sys.argv[2])

    valid = 0
    energys = []
    total = len(point_clouds)

    for i, x in enumerate(point_clouds):
        rdmol, mol_ob, energy = cloud2mol(x[..., :3], x[..., 3], sanitize=False)
        if rdmol is None:
            continue
        rdmol.SetProp("_Name", str(i))
        if energy < np.inf:
            rdmol.SetProp("_Energy", str(energy))
            energys.append(energy)
        else:
            rdmol.SetProp("_Energy", "Infty")
        writer.write(rdmol)
        valid += 1
    writer.close()
    print(f"Saved {valid} valid molecules over {total} molecules in {sys.argv[2]}")
    print(f"mean energy : {np.mean(energys)}")