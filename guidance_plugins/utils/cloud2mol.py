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

from targetdiff.utils.transforms import get_atomic_number_from_index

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

def center_xyz_coords(coords):
    num_coords = len(coords)

    mean_x = coords[:, 0].sum() / num_coords
    mean_y = coords[:, 1].sum() / num_coords
    mean_z = coords[:, 2].sum() / num_coords

    print(f"Mean of x column: {mean_x}")
    print(f"Mean of y column: {mean_y}")
    print(f"Mean of z column: {mean_z}")
        
    coords_centered = coords.clone()  # Create a copy of the tensor to avoid in place operations
    coords_centered[:, 0] = coords_centered[:, 0] - mean_x
    coords_centered[:, 1] = coords_centered[:, 1] - mean_y
    coords_centered[:, 2] = coords_centered[:, 2] - mean_z

    print(f"coords_centered: {coords_centered}")
    return coords_centered

def cloud2mol(
    coords: np.ndarray,
    types: np.ndarray,
    bond_timeout: float = 5.0,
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

    coords = center_xyz_coords(coords)

    print(f"getting atomic nums from index")
    print(f"types.type before: {types.type}")
    types = get_atomic_number_from_index(types, mode='add_aromatic')

    # print(f"types.type after: {types.type}")

    _pt = Chem.GetPeriodicTable()

    # Convert arrays to lists for easier processing
    try:
        coord_strs = ["\t".join([f"{c:.6f}" for c in cs]) for cs in coords.tolist()]
        atom_symbols = [_pt.GetElementSymbol(int(atomic)) for atomic in types]
    except Exception as e:
        print(f"Error converting coordinates or types: {e}")
        return None, None, None

    # Construct the XYZ string
    xyz_str_header = f"{str(len(coords))}\n\n"
    xyz_strs = [
        f"{atom}\t{coord_str}" for coord_str, atom in zip(coord_strs, atom_symbols)
    ]
    xyz_str = xyz_str_header + "\n".join(xyz_strs)
    
    print(f"old XYZ String:\n{xyz_str}")

    # hardcode new string which is a sample output from edm for testing
#     xyz_str = """40

# H       0.142007        2.113105        -2.542324
# S       0.502673        0.413217        2.716240
# H       -4.095137       1.806990        -0.691305
# F       -3.366352       1.071940        -1.044213
# N       -0.294207       2.043485        0.841936
# C       0.899464        0.100664        1.751276
# H       -1.921270       2.561415        -1.636253
# H       3.210053        -2.495948       2.090298
# C       0.149469        1.023833        -2.488935
# P       1.743087        1.520760        -0.433265
# H       2.792688        1.265405        -0.237808
# H       -0.802425       -1.524583       -2.380702
# C       -0.122365       -0.906099        1.174703
# H       -0.631266       2.321316        1.816019
# O       1.255443        -2.877666       1.578957
# H       -1.140810       -0.524097       1.370760
# C       -2.143000       1.493547        -1.563008
# H       1.158699        -0.402276       -1.225241
# H       2.334324        -0.667042       3.161816
# H       0.286298        0.566310        -3.494822
# H       1.605748        2.552192        -0.790981
# C       1.356405        0.598672        -1.616436
# C       -3.664496       -0.296218       -0.986714
# H       0.035630        -1.036588       0.106497
# H       1.652615        2.075572        1.586254
# H       3.070914        0.038712        1.665455
# C       2.252258        -0.591500       2.062372
# H       -0.806468       -2.929708       1.515616
# C       -1.201963       0.554303        -1.992247
# C       0.011405        -2.271527       1.870890
# H       -0.972955       1.428266        0.387571
# C       -1.516275       -0.801826       -1.982553
# H       2.241988        0.622944        -2.310219
# C       -4.621995       -0.629555       -0.571040
# I      2.958422        -1.999889       -0.215755
# C       2.404554        -2.024570       1.509732
# H       -2.980799       -2.294439       -1.462319
# H       -0.080121       -2.122304       2.971683
# C       1.039514        1.450655        0.960922
# C       -2.741753       -1.227472       -1.472857
# """

#     print(f"new XYZ String:\n{xyz_str}")

    # # Find the index of the first occurrence of *
    # first_star_index = xyz_str.find('*')

    # # Truncate the string if * is found
    # if first_star_index != -1:
    #     xyz_str = xyz_str[:first_star_index]

    #     # Split the truncated string into lines
    #     truncated_lines = xyz_str.splitlines()

    #     # Remove the first two lines (header) since you want to override it
    #     truncated_lines = truncated_lines[2:]

    #     # Recalculate the number of atoms after truncation
    #     # This is done by counting the number of lines left after removing the header
    #     num_atoms_after_truncation = len(truncated_lines)

    #     # Construct the header with the updated number of atoms
    #     xyz_str_header = f"{str(num_atoms_after_truncation)}\n\n"

    #     # Override xyz_str with the new header and remaining lines
    #     xyz_str = xyz_str_header + "\n".join(truncated_lines)
    #     print(f"Truncated XYZ String:\n{xyz_str}")

    energy = np.inf
    try:
        print(f"got to here")
        # Create Pybel molecule from XYZ string
        mol = pybel.readstring("xyz", xyz_str)
        print(f"got to here2")
        print(f"Pybel Molecule: {mol}")
        
        # Infer bonds using a timeout
        mol_b = func_timeout(bond_timeout, _infer_bonds_, args=(mol,))
        print(f"Inferred Bonds: {mol_b}")

        # Convert to RDKit molecule
        mol_str = mol_b.write("mol")
        # mol_str = mol.write("mol")
        print(f"mol_str: {mol_str}")
        # rdkit_mol = Chem.MolFromMolBlock(mol_str, removeHs=False, sanitize=sanitize)
        rdkit_mol = Chem.MolFromMolBlock(mol_str, removeHs=False, sanitize=sanitize)
        print(f"RDKit Molecule: {rdkit_mol}")

        # Perform a sanity check
        sanity_check_mol = Chem.MolFromSmiles(Chem.MolToSmiles(rdkit_mol))
        sanity_check_mol = Chem.MolFromSmiles(Chem.MolToSmiles(rdkit_mol,canonical=True))       
        # sanity_check_mol = rdkit_mol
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
                print(f"got to energy eval")
                # Chem.GetSSSR(rdkit_mol) # finds rings and caches where those rings are in the ligand, if the rings are not initialized / cached, RDKit forcefield function complains
                # ff_props = AllChem.MMFFGetMoleculeProperties(rdkit_mol, mmffVariant="MMFF94s", mmffVerbosity=2)
                # print(f"ff_props: {ff_props}")
                # ff = AllChem.MMFFGetMoleculeForceField(rdkit_mol, ff_props, ignoreInterfragInteractions=True)
                ff = AllChem.UFFGetMoleculeForceField(rdkit_mol)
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