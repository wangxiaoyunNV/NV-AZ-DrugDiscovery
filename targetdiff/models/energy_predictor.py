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

class energyPredictor:
    def __init__(self, config, protein_pos, batch_protein, batch_ligand, energy_drift_opt):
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


        # def sample_diffusion(self, protein_pos, protein_v, batch_protein, protein_group_idx,
        #                  init_ligand_pos, init_ligand_v, ligand_v_aux, batch_ligand, ligand_group_idx,
        #                  prior_centers, prior_stds, prior_num_atoms, batch_prior, prior_group_idx,
        #                  ligand_decomp_batch, ligand_decomp_index,
        #                  ligand_atom_mask=None,
        #                  ligand_fc_bond_index=None, init_ligand_fc_bond_type=None, batch_ligand_bond=None,
        #                  num_steps=None, center_pos_mode=None,
        #                  energy_drift_opt=None,
        #                  full_protein_pos=None, full_batch_protein=None
        #                  ):

        # if num_steps is None:
        #     num_steps = self.num_timesteps
        # num_graphs = batch_protein.max().item() + 1
        # protein_pos, init_ligand_pos, offset = center_pos(
        #     protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)

        # pos_traj, v_traj, bond_traj = [], [], []
        # v0_pred_traj, vt_pred_traj = [], []
        # bt_pred_traj = []
        # ligand_pos, ligand_v, ligand_bond = init_ligand_pos, init_ligand_v, init_ligand_fc_bond_type
        # # time sequence
        # time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        # for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
        #     t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=protein_pos.device)
        #     preds = self(
        #         protein_pos=protein_pos,
        #         protein_v=protein_v,
        #         batch_protein=batch_protein,
        #         protein_group_idx=protein_group_idx,

        #         init_ligand_pos=ligand_pos,
        #         init_ligand_v=ligand_v,
        #         init_ligand_v_aux=ligand_v_aux,
        #         batch_ligand=batch_ligand,
        #         ligand_group_idx=ligand_group_idx,
        #         ligand_fc_bond_index=ligand_fc_bond_index,
        #         init_ligand_fc_bond_type=ligand_bond,

        #         prior_centers=prior_centers,
        #         prior_stds=prior_stds,
        #         batch_prior=batch_prior,
        #         prior_group_idx=prior_group_idx,

        #         ligand_atom_mask=ligand_atom_mask,  # if scaffold only, 1=scaffold, 0=arms
        #         time_step=t
        #     )

        #     # Compute posterior mean and variance
        #     if self.model_mean_type == 'noise':
        #         pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
        #         pos0_from_e = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
        #         v0_from_e = preds['pred_ligand_v']
        #     elif self.model_mean_type == 'C0':
        #         pos0_from_e = preds['pred_ligand_pos']
        #         v0_from_e = preds['pred_ligand_v']
        #     else:
        #         raise ValueError

        #     pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=ligand_pos, t=t, batch=batch_ligand)
        #     pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
        #     # no noise when t == 0
        #     nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)

        #     log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
        #     log_ligand_v = index_to_log_onehot(ligand_v, self.num_classes)
        #     log_model_prob = self.atom_type_trans.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
        #     ligand_v_next = log_sample_categorical(log_model_prob)
        #     if ligand_atom_mask is not None:
        #         ligand_v_next[ligand_atom_mask == 0] = ligand_v[ligand_atom_mask == 0]

        #     v0_pred_traj.append(log_ligand_v_recon.clone().cpu())
        #     vt_pred_traj.append(log_model_prob.clone().cpu())

        #     # bond
        #     if self.bond_diffusion:
        #         log_ligand_b_recon = F.log_softmax(preds['pred_bond'], dim=-1)
        #         log_ligand_b = index_to_log_onehot(ligand_bond, self.num_bond_classes)
        #         log_b_model_prob = self.bond_type_trans.q_v_posterior(
        #             log_ligand_b_recon, log_ligand_b, t, batch_ligand_bond)
        #         ligand_b_next = log_sample_categorical(log_b_model_prob)
        #         ligand_bond = ligand_b_next
        #         bt_pred_traj.append(log_b_model_prob.clone().cpu())
        #         bond_traj.append(ligand_bond.clone().cpu())

        #     if energy_drift_opt is not None:
        #         all_energy_grad = 0.
        #         xt = ligand_pos
        #         xt.requires_grad = True

        #         for drift in energy_drift_opt:
        #             energy_grad = 0.


    # def vanDerWaals(self, x_0_pred, previous_distance_vector, distances, clash_losses):
    # # def vanDerWaals(self, x_0_pred):
    #     # heuristic / van der waals equation goes here

    #     # x_0_pred is the initial ligand pos
    #     print("protein_pos in vanDerWaals():", self.protein_pos)
    #     print("Type of protein_pos in vanDerWaals():", type(self.protein_pos))
    #     # center pos
    #     # self.center_pos_mode = self.config.sample.center_pos_mode  # ['none', 'protein']
    #     protein_pos, init_ligand_pos, offset = self.center_pos(self.protein_pos, x_0_pred, self.batch_protein, self.batch_ligand)
        
    #     xt = init_ligand_pos # we skip out on updating gradients of xt, don't treat xt as a learnable neural network
    #     ori_x0 = xt + offset[self.batch_ligand] # ori_x0 is the actual (not predicted) original ligand position prior to any noise, it is used to calc clash loss as a baseline for comparing how the current ligand position deviates or clashes with the protein pocket
        
    #     # # Initialize lists to store distances
    #     # distances = []

    #     # # Assume `energy` and `previous_distance` are defined
    #     # previous_distance = float('inf')  # Start with a large initial value for comparison

    #     if self.energy_drift_opt is not None:
    #         for drift in self.energy_drift_opt:
    #             if drift['type'] == 'clash':
    #                 num_drifts = sum(1 for drift in self.energy_drift_opt if drift['type'] == 'clash')
    #                 print(f"Number of drifts: {num_drifts}")
    #                 print(f"drift: {drift}")
    #                 loss_clash = compute_batch_clash_loss(
    #                     self.protein_pos, ori_x0, self.batch_protein, self.batch_ligand,
    #                     sigma=drift['sigma'], surface_ct=drift['gamma'])
    #                 # add distance penalty term here between ligand and protein
    #                 print(f"loss clash type: {loss_clash.shape}")
    #                 print(f"loss clash is: {loss_clash}")
    #                 print(f"protein_pos shape: {protein_pos.shape}")
    #                 print(f"init_ligand_pos shape: {init_ligand_pos.shape}")
    #                 print(f"x_0_pred shape: {x_0_pred.shape}")
    #                 print(f"ori_x0 shape: {ori_x0.shape}")
    #                 protein_center = protein_pos.mean(dim=0)  # Shape: (3,)
    #                 print(f"protein_center: {protein_center}")
    #                 ligand_center = init_ligand_pos.mean(dim=0)  # Shape: (3,)
    #                 print(f"ligand_center: {ligand_center}")
    #                 # distance = torch.norm(protein_center - ligand_center)  # Scalar
    #                 distance_vector = ligand_center - protein_center  # Vector difference
    #                 # print("distance: ", distance)
    #                 # print(f"distance: {distance}")
    #                 print("distance: ", distance_vector)
    #                 print(f"distance: {distance_vector}")
    #                 # distances.append(distance.item())
    #                 distances.append(distance_vector.tolist())  # Append as list for easy viewing
    #                 clash_losses.append(loss_clash.item())
    #                 # Check if distance decreased compared to the previous step
    #                 # if previous_distance != float('inf'):
    #                 #     if distance < previous_distance:
    #                 #         print(f"Distance decreased from {previous_distance} to {distance}")
    #                 #     else:
    #                 #         print(f"Distance increased from {previous_distance} to {distance}")

    #                 if previous_distance_vector is not None:
    #                     if (distance_vector - previous_distance_vector).norm() < 1e-6:
    #                         print(f"Distance vector remained approximately the same.")
    #                     else:
    #                         print(f"Distance vector changed from {previous_distance_vector} to {distance_vector}")


    #                 # print(f"init_ligand_pos: {init_ligand_pos}")

    #                 # previous_distance = distance
    #                 # previous_distance_vector = distance_vector

    #                 # distance_penalty = 0.05*(distance)**2

    #                 distance_magnitude = torch.norm(distance_vector)  # Magnitude of the vector
    #                 distance_penalty = 0.05 * (distance_magnitude) ** 2

    #                 energy = loss_clash + distance_penalty
    #                 # print(f"distance shape: {distance.shape}")
    #                 print(f"distance vector: {distance_vector}")
    #                 print(f"distance magnitude: {distance_magnitude}")
    #                 # energy = energy + 0.01*(distance)**2 # maybe have coefficient / weight decrease over time
    #                 print(f"distance penalty is: {distance_penalty}")
    #                 print(f"total energy is: {energy}")
    #         # After the loop, you can print the tracked distances
    #         print("Distances over time:")
    #         for i, dist in enumerate(distances):
    #             print(f"Step {i}: Distance = {dist}")

    #         print("Clash losses over time:")
    #         for i, clash_loss in enumerate(clash_losses):
    #             print(f"Step {i}: Clash Loss = {clash_loss}")
    #     # constant_energy = torch.rand(1, dtype=torch.float32, device=self.protein_pos.device)
    #     # print(f"constant_energy: {constant_energy}")
    #     print(f"energy is: {energy}")
    #     plot(distances, clash_losses)
    #     print("plotting...")
    #     return energy, previous_distance_vector, distances
    #     # return energy

#######################################################
    # def vanDerWaals(self, x_0_pred, previous_distance_vector, distances, clash_losses, protein_positions, ligand_positions):
    #     # Center pos
    #     protein_pos, init_ligand_pos, offset = self.center_pos(self.protein_pos, x_0_pred, self.batch_protein, self.batch_ligand)
        
    #     xt = init_ligand_pos  # Skip updating gradients
    #     ori_x0 = xt + offset[self.batch_ligand]  # Original ligand position

    #     if self.energy_drift_opt is not None:
    #         for drift in self.energy_drift_opt:
    #             if drift['type'] == 'clash':
    #                 num_drifts = sum(1 for drift in self.energy_drift_opt if drift['type'] == 'clash')
    #                 print(f"Number of drifts: {num_drifts}")
    #                 print(f"drift: {drift}")
    #                 loss_clash = compute_batch_clash_loss(
    #                     self.protein_pos, ori_x0, self.batch_protein, self.batch_ligand,
    #                     sigma=drift['sigma'], surface_ct=drift['gamma'])
                    
    #                 protein_center = protein_pos.mean(dim=0)  # Shape: (3,)
    #                 ligand_center = init_ligand_pos.mean(dim=0)  # Shape: (3,)
    #                 distance_vector = ligand_center - protein_center  # Vector difference
                    
    #                 distances.append(distance_vector.tolist())  # Append as list for easy viewing
    #                 clash_losses.append(loss_clash.item())

    #                 if previous_distance_vector is not None:
    #                     if (distance_vector - previous_distance_vector).norm() < 1e-6:
    #                         print(f"Distance vector remained approximately the same.")
    #                     else:
    #                         print(f"Distance vector changed from {previous_distance_vector} to {distance_vector}")

    #                 distance_magnitude = torch.norm(distance_vector)  # Magnitude of the vector
    #                 distance_penalty = 0.1 * (distance_magnitude) ** 2
    #                 energy = loss_clash + distance_penalty

    #                 protein_positions.append(protein_center.tolist())
    #                 ligand_positions.append(ligand_center.tolist())

    #             print("Distances over time:")
    #             for i, dist in enumerate(distances):
    #                 print(f"Step {i}: Distance = {dist}")

    #             print("Clash losses over time:")
    #             for i, clash_loss in enumerate(clash_losses):
    #                 print(f"Step {i}: Clash Loss = {clash_loss}")
        
    #     print(f"energy is: {energy}")

    #     return energy, previous_distance_vector, distances, protein_positions, ligand_positions
########################################################
    def vanDerWaals(self, x_0_pred, previous_distance_vector, distances, clash_losses, protein_positions, ligand_positions, protein_radii, ligand_radii):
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
                    distance_penalty = 0.05 * (distance_magnitude) ** 2
                    energy = loss_clash + distance_penalty

                    # Append positions and radii
                    protein_positions.append([protein_center.tolist(), protein_radii])
                    ligand_positions.append([ligand_center.tolist(), ligand_radii])

                    
                    # protein_positions.append(protein_center.tolist())
                    # ligand_positions.append(ligand_center.tolist())

                    # Print debug info
                    print("Distances over time:")
                    for i, dist in enumerate(distances[:2]):
                        print(f"Step {i}: Distance = {dist}")

                    print("Clash losses over time:")
                    for i, clash_loss in enumerate(clash_losses[:2]):
                        print(f"Step {i}: Clash Loss = {clash_loss}")
            
            print(f"energy is: {energy}")

        return energy, previous_distance_vector, distances, protein_positions, ligand_positions
