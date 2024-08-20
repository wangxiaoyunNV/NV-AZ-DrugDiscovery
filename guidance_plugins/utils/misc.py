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

class EarlyStopping:
    def __init__(self, patience=5):
        """
        Args:
            patience (int): Number of epochs with no improvement in both reconstruction rate 
                            and mean energy after which training will be stopped.
        """
        self.patience = patience
        self.best_reconstruction_rate = None
        self.best_mean_energy = None
        self.epochs_no_improve = 0
        self.stop = False

    def __call__(self, current_reconstruction_rate, current_mean_energy):
        """
        Args:
            current_reconstruction_rate (float): The current epoch's reconstruction rate.
            current_mean_energy (float): The current epoch's mean energy.

        Returns:
            None
        """
        # Determine if there has been an improvement in reconstruction rate or mean energy
        reconstruction_improved = (
            self.best_reconstruction_rate is None or current_reconstruction_rate > self.best_reconstruction_rate
        )
        energy_decreased = (
            self.best_mean_energy is None or current_mean_energy < self.best_mean_energy
        )

        # Update best values if improvement is seen
        if reconstruction_improved or energy_decreased:
            if reconstruction_improved:
                self.best_reconstruction_rate = current_reconstruction_rate
            if energy_decreased:
                self.best_mean_energy = current_mean_energy
            self.epochs_no_improve = 0
        else:
            if current_reconstruction_rate >= 0.7:
                self.epochs_no_improve += 1
            else:
                self.epochs_no_improve = 0

        # Stop if both conditions have not improved for the specified patience
        if self.epochs_no_improve >= self.patience:
            self.stop = True
