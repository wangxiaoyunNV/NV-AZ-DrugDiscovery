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

from guidance_plugins import forcefield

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
            protein_pos = protein_pos - offset[batch_protein] # shape of offset = batch_size * 3, it is an array containing the center of each protein in the batch
            if ligand_pos is not None:
                ligand_pos = ligand_pos - offset[batch_ligand]
            # print('offset: ', offset)
        else:
            raise NotImplementedError
        return protein_pos, ligand_pos, offset

    def calcFF(self, init_ligand_pos, init_ligand_v):
        if self.energy_drift_opt is not None:
            for drift in self.energy_drift_opt:
                if drift['type'] == 'clash':
                    num_drifts = sum(1 for drift in self.energy_drift_opt if drift['type'] == 'clash')
                    print(f"Number of drifts: {num_drifts}")
                    print(f"drift: {drift}")
                    print(f"ligand_pos before centering: {init_ligand_pos}")
                    # Center pos
                    # protein_pos, init_ligand_pos, offset = self.center_pos(self.protein_pos, x_0_pred, self.batch_protein, self.batch_ligand)
                    protein_pos, init_ligand_pos, offset = self.center_pos(self.protein_pos, init_ligand_pos, self.batch_protein, self.batch_ligand)
                    
                    xt = init_ligand_pos  # Skip updating gradients
                    ori_x0 = xt + offset[self.batch_ligand]  # Original ligand position
                
                    # init_ligand_v = torch.unsqueeze(init_ligand_v, dim=-1).unsqueeze(0).float()
                    init_ligand_v = torch.unsqueeze(init_ligand_v, dim=-1).unsqueeze(0)
                    print(f"ori_x0: Value = {ori_x0}, Type = {type(ori_x0)}, Shape = {ori_x0.shape} ")
                    print(f"init_ligand_v: Value = {init_ligand_v}, Type = {type(init_ligand_v)}, Shape = {init_ligand_v.shape}")

                    print(f"ligand_pos after centering: {init_ligand_pos}")
                    # print(f"ligand_v: {ligand_v}")

                    '''
                    format:
                    position tensor: [batch_size, num_atoms, 3]
                    atom type tensor: [batch_size, num_atoms]
                    '''
                    # energy_batch, grad_batch = forcefield.score( # inputs are position and atom types for an ENTIRE BATCH of ligand molecules, output is energy for the ENTIRE BATCH
                    #     ori_x0, init_ligand_v, require_grad=True
                    # )

                    print(f"type ori_x0: {type(ori_x0)}")
                    print(f"init_ligand_v: {type(init_ligand_v)}")
                    energy_batch, grad_batch = forcefield.score(
                        ori_x0.unsqueeze(0),           # Add batch dimension to ori_x0
                        init_ligand_v,     # Add batch dimension to init_ligand_v
                        require_grad=True
                    )

                    print(f"energy_batch: {energy_batch}")
                    print(f"grad_batch: {grad_batch}")
                    print(f"energy_batch.requires_grad: {energy_batch.requires_grad}")
                    loss_clash = torch.nanmean(energy_batch)
                    print(f"loss_clash.requires_grad: {loss_clash.requires_grad}")
                    print(f"mean clash_loss: {loss_clash}")
                    #  not sure what to do with grad_batch yet?????

        return energy_batch, grad_batch

    # def vanDerWaals(self, x_0_pred, previous_distance_vector, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers, tradeoff_coeff, clash_loss_coeff):
    def vanDerWaals(self, init_ligand_pos, init_ligand_v, previous_distance_vector, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers, tradeoff_coeff, clash_loss_coeff):
        print(f"ligand_pos before centering: {init_ligand_pos}")
        # Center pos
        # protein_pos, init_ligand_pos, offset = self.center_pos(self.protein_pos, x_0_pred, self.batch_protein, self.batch_ligand)
        protein_pos, init_ligand_pos, offset = self.center_pos(self.protein_pos, init_ligand_pos, self.batch_protein, self.batch_ligand)
        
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
###############################
                    # # init_ligand_v = torch.unsqueeze(init_ligand_v, dim=-1).unsqueeze(0).float()
                    # init_ligand_v = torch.unsqueeze(init_ligand_v, dim=-1).unsqueeze(0)
                    # print(f"ori_x0: Value = {ori_x0}, Type = {type(ori_x0)}, Shape = {ori_x0.shape} ")
                    # print(f"init_ligand_v: Value = {init_ligand_v}, Type = {type(init_ligand_v)}, Shape = {init_ligand_v.shape}")

                    # print(f"ligand_pos after centering: {init_ligand_pos}")
                    # # print(f"ligand_v: {ligand_v}")

                    # '''
                    # format:
                    # position tensor: [batch_size, num_atoms, 3]
                    # atom type tensor: [batch_size, num_atoms]
                    # '''
                    # # energy_batch, grad_batch = forcefield.score( # inputs are position and atom types for an ENTIRE BATCH of ligand molecules, output is energy for the ENTIRE BATCH
                    # #     ori_x0, init_ligand_v, require_grad=True
                    # # )

                    # print(f"type ori_x0: {type(ori_x0)}")
                    # print(f"init_ligand_v: {type(init_ligand_v)}")
                    # energy_batch, grad_batch = forcefield.score(
                    #     ori_x0.unsqueeze(0),           # Add batch dimension to ori_x0
                    #     init_ligand_v,     # Add batch dimension to init_ligand_v
                    #     require_grad=True
                    # )

                    # print(f"energy_batch: {energy_batch}")
                    # print(f"grad_batch: {grad_batch}")
                    # print(f"energy_batch.requires_grad: {energy_batch.requires_grad}")
                    # loss_clash = torch.nanmean(energy_batch)
                    # print(f"loss_clash.requires_grad: {loss_clash.requires_grad}")
                    # print(f"mean clash_loss: {loss_clash}")
                    # #  not sure what to do with grad_batch yet?????

                    # # assert(False)
####################################                    
                    # loss_clash = clash_loss_coeff * loss_clash
####################################
                    ligand_center_mean = scatter_mean(init_ligand_pos, self.batch_ligand, dim=0)
                    # protein_center_mean = scatter_mean(self.protein_pos, self.batch_protein, dim=0)
                    distance_mean = ligand_center_mean.norm(dim=1).mean() # since protein center is known to always be fixed at 0, we take the norm which measures the distance between ligand_center to 0 to find distance between ligand and protein centers
                    distance_vector = distance_mean
####################################
                    protein_center = protein_pos.mean(dim=0)  # Shape: (3,)
                    ligand_center = init_ligand_pos.mean(dim=0)  # Shape: (3,)
                    # distance_vector = ligand_center - protein_center  # Vector difference
                    
                    distances.append(distance_vector.tolist())  # Append as list for easy viewing
                    clash_losses.append(loss_clash.item())

                    if previous_distance_vector is not None:
                        if (distance_vector - previous_distance_vector).norm() < 1e-6:
                            print(f"Distance vector remained approximately the same.")
                        else:
                            print(f"Distance vector changed from {previous_distance_vector} to {distance_vector}")

                    previous_distance_vector = distance_vector

                    distance_magnitude = torch.norm(distance_vector)  # Magnitude of the vector
                    # distance_penalty = tradeoff_coeff * (distance_magnitude) ** 2
                    distance_penalty = 0.05 * (distance_magnitude) ** 2
                    # distance_penalty = 20 * (distance_magnitude) ** 2
                    # energy = loss_clash + distance_penalty
                    energy = loss_clash
                    distance_penalty = distance_penalty.detach()

                    print(f"distance vector: {distance_vector}")
                    print(f"distance magnitude: {distance_magnitude}")
                    print(f"distance penalty is: {distance_penalty}")
                    print(f"total energy is: {energy}")
                    
                    energies.append(energy.item())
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
            # Plot distance vectors and clash losses
            plot_clash_loss_and_distances(clash_losses, distances)
            print("plotting...")

            self.plot_energies_and_distances(clash_losses, distances, energies)

        return energy, energies, previous_distance_vector, distances, protein_positions, ligand_positions, protein_centers, ligand_centers
    
    def plot_energies_and_distances(self, clash_losses, distances, energies, clash_loss_scale=1000):
        # Compute L2 norms of the distance vectors
        distance_magnitudes = [torch.norm(torch.tensor(dist)).item() for dist in distances]

        # Scale clash losses
        scaled_clash_losses = [clash_loss * clash_loss_scale for clash_loss in clash_losses]

        # Plotting distances, clash losses, and energies on the same plot
        plt.figure(figsize=(10, 5))

        # Plot L2 distance magnitudes
        plt.plot(distance_magnitudes, label="Distance Magnitude", color="blue")

        # Plot scaled clash losses
        plt.plot(scaled_clash_losses, label=f"Clash Loss (scaled x{clash_loss_scale})", color="red")

        # Plot energies
        plt.plot(energies, label="Energy", color="green")

        # Labeling the plot
        plt.xlabel("Iteration")
        plt.ylabel("Value")
        plt.title("Distance Magnitudes, Scaled Clash Losses, and Energies over Iterations")
        plt.legend()

        # Save the plot as a PNG file
        plt.savefig("distances_clash_losses_energies.png", format="png", dpi=300)

        # Close the plot
        plt.close()

def plot_clash_loss_and_distances(clash_losses, distances):
    time_steps = list(range(len(clash_losses)))  # Assuming clash_losses and distances have the same length
    fig, ax1 = plt.subplots()

    # Plot clash loss
    color = 'tab:red'
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Clash Loss', color=color)
    ax1.plot(time_steps, clash_losses, color=color, marker='o', label='Clash Loss')
    ax1.tick_params(axis='y', labelcolor=color)

    # Create a second y-axis for distance
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Distance', color=color)
    ax2.plot(time_steps, distances, color=color, marker='x', linestyle='--', label='Distance')
    ax2.tick_params(axis='y', labelcolor=color)

    # Add a title and show the plot
    plt.title('Clash Loss and Distance Over Time Steps')
    fig.tight_layout()  # Adjust layout to prevent overlap
    
    # Save the plot as a PNG file
    plt.savefig("clash_loss_and_distances.png", format="png", dpi=300)
    plt.close()
    plt.show()