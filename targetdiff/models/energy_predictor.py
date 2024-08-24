import torch

import numpy as np

import sys
import os
import pathlib
# Add parent directory of the current script to sys.path
current_dir = pathlib.Path(__file__).resolve().parent
grandparent_dir = current_dir.parent.parent
sys.path.append(str(grandparent_dir))

# Now print sys.path to verify
print(sys.path)

from modules.van_der_waals import compute_batch_clash_loss
from torch_scatter import scatter_mean

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import webbrowser
import json

import torch

class energyPredictor(torch.nn.Module):
    def __init__(self, config, protein_pos, batch_protein, batch_ligand, energy_drift_opt):
        super().__init__()
        self.config = config
        self.protein_pos = protein_pos
        # self.ori_x0 = ori_x0 # ori_x0 is the actual (not predicted) original ligand position prior to any noise, it is used to calc clash loss as a baseline for comparing how the current ligand position deviates or clashes with the protein pocket
        self.batch_protein = batch_protein
        self.batch_ligand = batch_ligand
        self.energy_drift_opt = energy_drift_opt

    def center_pos(self, protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein'):
        mode = 'protein'
        print("mode: " + str(mode))

        print("Type of protein_pos in center_pos():", type(protein_pos))
        # protein_pos = torch.tensor(protein_pos)
        # protein_pos = self.protein_pos
        # Example conversion if protein_pos is a list or numpy array
        if isinstance(protein_pos, (list, np.ndarray)):
            protein_pos = torch.tensor(protein_pos, dtype=torch.float32)  # Ensure you specify dtype

        print("Type of protein_pos:", type(protein_pos))
        print("Type of batch_protein:", type(batch_protein))

        if mode == 'none':
            offset = 0.
            pass
        elif mode == 'protein':
            offset = scatter_mean(protein_pos, batch_protein, dim=0)
            protein_pos = protein_pos - offset[batch_protein]
            if ligand_pos is not None:
                ligand_pos = ligand_pos - offset[batch_ligand]
            # print('offset: ', offset)
        else:
            raise NotImplementedError
        return protein_pos, ligand_pos, offset


    def vanDerWaals(self, x_0_pred, previous_distance_vector, distances, clash_losses, protein_positions, ligand_positions, protein_centers, ligand_centers, tradeoff_coeff):
        # Center pos
        protein_pos, init_ligand_pos, offset = self.center_pos(self.protein_pos, x_0_pred, self.batch_protein, self.batch_ligand)
        
        xt = init_ligand_pos  # Skip updating gradients
        ori_x0 = xt + offset[self.batch_ligand]  # Original ligand position

        if self.energy_drift_opt is not None:
            for drift in self.energy_drift_opt:
                if drift['type'] == 'clash':
                    num_drifts = sum(1 for drift in self.energy_drift_opt if drift['type'] == 'clash')
                    print(f"Number of drifts: {num_drifts}")
                    print(f"drift: {drift}")
                    loss_clash = compute_batch_clash_loss(
                        self.protein_pos, ori_x0, self.batch_protein, self.batch_ligand,
                        sigma=drift['sigma'], surface_ct=drift['gamma'])
                    
                    protein_center = protein_pos.mean(dim=0)  # Shape: (3,)
                    ligand_center = init_ligand_pos.mean(dim=0)  # Shape: (3,)
                    distance_vector = ligand_center - protein_center  # Vector difference
                    
                    distances.append(distance_vector.tolist())  # Append as list for easy viewing
                    clash_losses.append(loss_clash.item())

                    if previous_distance_vector is not None:
                        if (distance_vector - previous_distance_vector).norm() < 1e-6:
                            print(f"Distance vector remained approximately the same.")
                        else:
                            print(f"Distance vector changed from {previous_distance_vector} to {distance_vector}")

                    distance_magnitude = torch.norm(distance_vector)  # Magnitude of the vector
                    distance_penalty = tradeoff_coeff * (distance_magnitude) ** 2
                    energy = loss_clash + distance_penalty
                    
                    # protein_positions.append(protein_center.tolist())
                    # ligand_positions.append(ligand_center.tolist())

                    protein_positions.append(protein_pos)
                    ligand_positions.append(init_ligand_pos)

                    protein_centers.append(protein_center.tolist())
                    ligand_centers.append(ligand_center.tolist())

                    # Print debug info
                    print("Distances over time:")
                    for i, dist in enumerate(distances[:2]):
                        print(f"Step {i}: Distance = {dist}")

                    print("Clash losses over time:")
                    for i, clash_loss in enumerate(clash_losses[:2]):
                        print(f"Step {i}: Clash Loss = {clash_loss}")
            
            print(f"energy is: {energy}")
            self.plot_energies_and_distances(clash_losses, distances)

        return energy, previous_distance_vector, distances, protein_positions, ligand_positions, protein_centers, ligand_centers
    
    def plot_energies_and_distances(self, clash_losses, distances):
        # Plotting distances and clash losses on the same plot
        plt.figure(figsize=(10, 5))

        # Plot distances
        plt.plot(distances, label="Distance", color="blue")

        # Plot clash losses
        plt.plot(clash_losses, label="Clash Loss", color="red")

        # Labeling the plot
        plt.xlabel("Iteration")
        plt.ylabel("Value")
        plt.title("Distances and Clash Losses over Iterations")
        plt.legend()

        # Save the plot as a PNG file
        plt.savefig("distances_clash_losses.png", format="png", dpi=300)

        # Close the plot
        plt.close()