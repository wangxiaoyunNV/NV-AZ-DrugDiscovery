# Similar to critic function from CEP --> used to learn energy function of molecules with little to no clashes

# use Van Der Waals Heuristic to evaluate energy of each molecule here

# This is Clasifier Guidance --> requires the training of another model on noisy molecules to do classification

####################
import torch

import sys
import os
import pathlib
# Add parent directory of the current script to sys.path
current_dir = pathlib.Path(__file__).resolve().parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

# Now print sys.path to verify
print(sys.path)

from models.molopt_score_model import ScorePosNet3D, log_sample_categorical
from models.energy_predictor import energyPredictor

import argparse
import os
import shutil
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.utils.tensorboard
import utils.misc as misc
import utils.train as utils_train
import utils.transforms as trans
from torch_geometric.transforms import Compose

from torch_scatter import scatter_sum, scatter_mean

from utils.data import PDBProtein # for VanDerWaals

from datasets import get_dataset # for loading dataset and checkpoint in targetdiff to extract x_t values
from torch_geometric.data import Batch
from datasets.pl_data import FOLLOW_BATCH
import time
from utils.evaluation import atom_num

def guided_diffusion_step(diffusion_model, energy_predictor, x_t, t, desired_energy, guidance_weight):
    # Unpack or compute necessary arguments for forward pass
    time_step = t

    # for key in x_t:
    #     if isinstance(x_t[key], torch.Tensor):
    #         if x_t[key].dtype not in [torch.float32, torch.float64]:
    #             x_t[key] = x_t[key].to(torch.float32)  # Convert to float32
    #         x_t[key].requires_grad_(True)
    #         print(f"Tensor {key} dtype: {x_t[key].dtype}, requires_grad: {x_t[key].requires_grad}")

    if isinstance(x_t, dict):
        protein_pos = x_t['protein_pos']
        protein_v = x_t['protein_v']
        batch_protein = x_t['batch_protein']
        init_ligand_pos = x_t['init_ligand_pos']
        init_ligand_v = x_t['init_ligand_v']
        batch_ligand = x_t['batch_ligand']
    else:
        # Handle other types accordingly
        raise TypeError("x_t should be a dictionary containing tensors")

    # Calculate the gradients of the energy loss with respect to x_t
    # energy_grads = torch.autograd.grad(energy_loss, x_t, retain_graph=True)[0]

    print(f"before eps 1 protein_pos: {protein_pos.requires_grad}")
    print(f"before eps 1 protein_v: {protein_v.requires_grad}")
    print(f"before eps 1 batch_protein: {batch_protein.requires_grad}")
    print(f"before eps 1 init_ligand_pos: {init_ligand_pos.requires_grad}")
    print(f"before eps 1 init_ligand_v: {init_ligand_v.requires_grad}")
    print(f"before eps 1 batch_ligand: {batch_ligand.requires_grad}")

    print(f"enable critic: {torch.is_grad_enabled()}")
    # Forward pass through the diffusion model to get the predicted noise
    eps_pred = diffusion_model(
        protein_pos=protein_pos,
        protein_v=protein_v,
        batch_protein=batch_protein,
        init_ligand_pos=init_ligand_pos,
        init_ligand_v=init_ligand_v,
        batch_ligand=batch_ligand,
        time_step=time_step
    )

    '''
    eps_pred = {
        'pred_ligand_pos': final_ligand_pos,
        'pred_ligand_v': final_ligand_v,
        'final_h': final_h,
        'final_ligand_h': final_ligand_h
    }
    '''
    for key, tensor in eps_pred.items():
        requires_grad_status = tensor.requires_grad
        print(f"tensor in eps_pred[{key}]: {tensor}")
        print(f"  Requires gradients: {requires_grad_status}")

    # Compute the predicted x_0 from the predicted noise
    x_0_pred = diffusion_model._predict_x0_from_eps(x_t, eps_pred, t, batch_ligand) # predicts initial state x0 from noise eps, considering the current state xt, noise pred_pos_noise, time, and batch info
    for key, tensor in x_t.items():
        print(f"Value of x_0_pred[{key}]:", tensor)
    # Forward pass through the energy predictor to get the predicted energy --> call vanDerWaals() function
    energy_pred = energy_predictor.vanDerWaals(x_0_pred).requires_grad_() # x_0 is the initial data without injected noise 
    # energy_pred = energy_predictor.vanDerWaals(x_0) # x_0 is the initial data without injected noise 

    print("energy_pred is: " + str(energy_pred))

    # Print type of energy_pred
    print(f"Type of energy_pred: {type(energy_pred)}")
    
    # Print the shapes
    print("Shape of energy_pred:", energy_pred.shape)
    for key, tensor in x_t.items():
        print(f"Shape of x_t[{key}]:", tensor.shape)

    # Calculate the loss between the predicted energy and the desired energy
    # energy_loss = energy_pred - desired_energy # this should be a neural network

    # for key in x_t:
    #     print(f"x_t[{key}]: {x_t[key]}, dtype: {x_t[key].dtype}, requires_grad: {x_t[key].requires_grad}")

    # energy_grads = torch.autograd.grad(energy_pred, x_t, retain_graph=True)[0] # no neural network is being trained here, p(x) is loaded from checkpoint and energy function is computed with heuristic
    # gradient tells you which direction to change the parameters/sample noise in order to decrease the energy loss or vanDerWaals clashes in this case
    
################################################################
    print(f"before backward_pass protein_pos: {protein_pos.requires_grad}")
    print(f"before backward_pass protein_v: {protein_v.requires_grad}")
    print(f"before backward_pass batch_protein: {batch_protein.requires_grad}")
    print(f"before backward_pass init_ligand_pos: {init_ligand_pos.requires_grad}")
    print(f"before backward_pass init_ligand_v: {init_ligand_v.requires_grad}")
    print(f"before backward_pass batch_ligand: {batch_ligand.requires_grad}")

    energy_pred.backward()
    print("Shape of energy_pred:", (energy_pred.shape))
    # Print the gradients of energy_pred (if needed)
    if energy_pred.grad is not None:
        print(f"\nenergy_pred.grad: {energy_pred.grad}")
    else:
        print(f"energy_pred.grad is None")

    print(f"after backward_pass protein_pos: {protein_pos.requires_grad}")
    print(f"after backward_pass protein_v: {protein_v.requires_grad}")
    print(f"after backward_pass batch_protein: {batch_protein.requires_grad}")
    print(f"after backward_pass init_ligand_pos: {init_ligand_pos.requires_grad}")
    print(f"after backward_pass init_ligand_v: {init_ligand_v.requires_grad}")
    print(f"after backward_pass batch_ligand: {batch_ligand.requires_grad}")

    energy_grads = {}
    # Print gradients of tensors in x_t after backward pass and store them in the dictionary
    print("\nGradients of tensors in x_t after backward pass:")
    for key, tensor in x_t.items():
        if tensor.grad is not None:
            print(f"x_t[{key}].grad: {tensor.grad}")
            energy_grads[key] = tensor.grad
        else:
            print(f"x_t[{key}].grad is None")
            energy_grads[key] = None

    # # Print the gradient dictionary
    # print("\nenergy_grads dictionary:")
    # print(energy_grads)
####################################################
    ''' energy_grads = {
        protein_pos
        protein_v
        batch_protein
        init_ligand_pos
        init_ligand_v
        batch_ligand
    }
    '''
    # Apply guidance: update the predicted noise with the energy gradients --> only apply on ligand position
    eps_guided_ligand_pos = eps_pred['pred_ligand_pos'] - guidance_weight * energy_grads['init_ligand_pos']

    # Return the guided noise prediction
    return eps_guided_ligand_pos # single variable output but in practice this guided noise is applied to every element / all 7 elements of x_t

def diffusion_process_with_energy_guidance(diffusion_model, energy_predictor, initial_noise, timesteps, desired_energy, guidance_weight): # this trains the model and computes gradient
    ''' x_t is a dict {
        protein_pos
        protein_v
        batch_protein
        init_ligand_pos
        init_ligand_v
        batch_ligand
    }
    '''
    pos_traj, v_traj = [], []
    # v0_pred_traj, vt_pred_traj = [], []

    x_t = initial_noise # x_t is the data at timestep t in the diffusion process
    for t in range(timesteps):
        print("time: " + str(t))
        x_t['init_ligand_pos'] = torch.tensor(x_t['init_ligand_pos'])
        x_t['init_ligand_pos'].requires_grad_(True) # Enable gradient computation for x_t
        eps_guided_ligand_pos = guided_diffusion_step(diffusion_model, energy_predictor, x_t, t, desired_energy, guidance_weight)
        x_t['init_ligand_pos'] = x_t['init_ligand_pos'] - eps_guided_ligand_pos # Update x_t with the guided noise --> only apply to ligand pos, since it doesn't make sense to apply to others
        # Detach each tensor in the dictionary x_t to prevent gradient accumulation
        x_t = {key: tensor.detach() for key, tensor in x_t.items()}

        ###########################
        # Now compute trajectories based on the generated molecules
        ligand_pos = x_t['init_ligand_pos']
        ligand_v = x_t['init_ligand_v']
        # Add initial positions and velocities
        pos_traj.append(ligand_pos.clone().cpu())
        v_traj.append(ligand_v.clone().cpu())
        ###########################
    return {
        'x_t': x_t,
        'pos_traj': pos_traj,
        'v_traj': v_traj,
    }

### taken from sample_diffusion.py in targetdiff to obtain the 7 values in x_t ###
def obtain_x_t_values(config, diffusion_model, data, num_samples, batch_size=16, pos_only=False, sample_num_atoms='prior', device='cuda:0'): 
    all_pred_pos, all_pred_v = [], []
    all_pred_pos_traj, all_pred_v_traj = [], []
    # all_pred_v0_traj, all_pred_vt_traj = [], []

    time_list = []
    num_batch = int(np.ceil(num_samples / batch_size))
    current_i = 0
    for i in tqdm(range(num_batch)):
        n_data = batch_size if i < num_batch - 1 else num_samples - batch_size * (num_batch - 1) # n_data is set to the batch size for all but the last batch, where it is adjusted to include any remaining samples.
        batch = Batch.from_data_list([data.clone() for _ in range(n_data)], follow_batch=FOLLOW_BATCH).to(device) # data.clone() creates n_data copies of the original data to form a batch

        # extract ligands
        t1 = time.time()
        with torch.no_grad():
            batch_protein = batch.protein_element_batch
            if sample_num_atoms == 'prior':
                pocket_size = atom_num.get_space_size(data.protein_pos.detach().cpu().numpy()) # why detach() here ??
                # pocket_size = atom_num.get_space_size(data.protein_pos.cpu().numpy())
                ligand_num_atoms = [atom_num.sample_atom_num(pocket_size).astype(int) for _ in range(n_data)]
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            elif sample_num_atoms == 'range':
                ligand_num_atoms = list(range(current_i + 1, current_i + n_data + 1))
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            elif sample_num_atoms == 'ref':
                batch_ligand = batch.ligand_element_batch
                ligand_num_atoms = scatter_sum(torch.ones_like(batch_ligand), batch_ligand, dim=0).tolist()
            else:
                raise ValueError
        
        # init ligand pos
        center_pos = scatter_mean(batch.protein_pos, batch_protein, dim=0)
        batch_center_pos = center_pos[batch_ligand]
        init_ligand_pos = batch_center_pos + torch.randn_like(batch_center_pos)

        # init ligand v
        if pos_only:
            init_ligand_v = batch.ligand_atom_feature_full
        else:
            uniform_logits = torch.zeros(len(batch_ligand), diffusion_model.num_classes).to(device)
            init_ligand_v = log_sample_categorical(uniform_logits)

        #### Call energy guidance instead of sampling process ####
            # Start with noisy molecules
        # initial_noise = torch.randn((args.batch_size, args.noise_dim)).to(args.device)
        initial_noise = {
            'protein_pos': batch.protein_pos,
            'protein_v': batch.protein_atom_feature.float(),
            'batch_protein': batch_protein,

            'init_ligand_pos': init_ligand_pos,
            'init_ligand_v': init_ligand_v,
            'batch_ligand': batch_ligand,
        }

        energy_predictor = energyPredictor(config, batch.protein_pos, batch_protein, batch_ligand, energy_drift_opt=config.sample.energy_drift) # take energy drift from config file

        desired_energy = torch.tensor([0] * args.batch_size).to(args.device) # this is an arbitrarily low energy --> all desired energies are 0

        # Generate molecules with guided diffusion
        ''' return type is x_t with 7 values 
        x_t = {
            protein_pos
            protein_v
            batch_protein
            init_ligand_pos
            init_ligand_v
            batch_ligand
        }
        ''' 
        generated_molecules_x_t = diffusion_process_with_energy_guidance( 
            diffusion_model,
            energy_predictor,
            initial_noise, # this must be a tensor that decomposes into 7 features: initial_noise = protein_pos, protein_v, batch_protein, init_ligand_pos, init_ligand_v, batch_ligand since it is set to x_t initially
            timesteps=args.timesteps,
            desired_energy=desired_energy,
            guidance_weight=args.guidance_weight
        )

        # # Example to save generated molecules
        torch.save(generated_molecules_x_t, os.path.join(ckpt_dir, 'generated_molecules.pt'))

        writer.close()

        ###########################################################
        # Compute Trajectories
        ligand_pos, ligand_v, ligand_pos_traj, ligand_v_traj = generated_molecules_x_t['x_t']['init_ligand_pos'], generated_molecules_x_t['x_t']['init_ligand_v'], generated_molecules_x_t['pos_traj'], generated_molecules_x_t['v_traj']

        # unbatch pos
        ligand_cum_atoms = np.cumsum([0] + ligand_num_atoms)
        ligand_pos_array = ligand_pos.cpu().numpy().astype(np.float64)
        all_pred_pos += [ligand_pos_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in
                            range(n_data)]  # num_samples * [num_atoms_i, 3]

        all_step_pos = [[] for _ in range(n_data)]
        for p in ligand_pos_traj:  # step_i
            p_array = p.cpu().numpy().astype(np.float64)
            for k in range(n_data):
                all_step_pos[k].append(p_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
        all_step_pos = [np.stack(step_pos) for step_pos in
                        all_step_pos]  # num_samples * [num_steps, num_atoms_i, 3]
        all_pred_pos_traj += [p for p in all_step_pos]

        # unbatch v
        ligand_v_array = ligand_v.cpu().numpy()
        all_pred_v += [ligand_v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in range(n_data)]

        all_step_v = unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms)
        all_pred_v_traj += [v for v in all_step_v]

        ###########################################################

        #### Rest of output for sampled trajectories ####
        t2 = time.time()
        time_list.append(t2 - t1)
        current_i += n_data
    
    for key, tensor in generated_molecules_x_t.items():
        print(f"generated_molecules_x_t[{key}]: {tensor}") # this needs to be formatted as pdb file of geneated molecule, then use evaluate_diffusion.py to evaluate quality of generation with Vina score, etc.
    # return generated_molecules_x_t, time_list
    return all_pred_pos, all_pred_v, all_pred_pos_traj, all_pred_v_traj, time_list

def unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms):
    all_step_v = [[] for _ in range(n_data)]
    for v in ligand_v_traj:  # step_i
        v_array = v.cpu().numpy()
        for k in range(n_data):
            all_step_v[k].append(v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
    all_step_v = [np.stack(step_v) for step_v in all_step_v]  # num_samples * [num_steps, num_atoms_i]
    return all_step_v

# Define necessary arguments
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # for diffusion model
    parser.add_argument('config', type=str, help='Path to the config file')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use for training')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training and validation')
    parser.add_argument('--noise_dim', type=int, default=128, help='Dimensionality of the initial noise')
    # parser.add_argument('--timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    parser.add_argument('--timesteps', type=int, default=10, help='Number of diffusion timesteps')
    parser.add_argument('--guidance_weight', type=float, default=0.1, help='Guidance weight for energy prediction')

    # for energy heuristic
    parser.add_argument('--ori_data_path', type=str, default='./data/test_set')
    # parser.add_argument('--batch_size', type=int, default=100)

    # for loading dataset and checkpoint of pretrained model for initializing x_t targetdiff params
    parser.add_argument('-i', '--data_id', type=int)
    # parser.add_argument('--batch_size', type=int, default=100)
    parser.add_argument('--result_path', type=str, default='./outputs')

    args = parser.parse_args()

    # Load configuration
    config = misc.load_config(args.config)

    print(f"enable main: {torch.is_grad_enabled()}")

    # Set up logging and directories
    log_dir = './logs_diffusion'
    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    vis_dir = os.path.join(log_dir, 'vis')
    os.makedirs(vis_dir, exist_ok=True)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)

    # Transforms
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(config.data.transform.ligand_atom_mode)
    transform_list = [
        protein_featurizer,
        ligand_featurizer,
        trans.FeaturizeLigandBond(),
    ]
    if config.data.transform.random_rot:
        transform_list.append(trans.RandomRotation())
    transform = Compose(transform_list)

    # # Model and energy predictor
    # diffusion_model = ScorePosNet3D(
    #     config.model,
    #     protein_atom_feature_dim=protein_featurizer.feature_dim,
    #     ligand_atom_feature_dim=ligand_featurizer.feature_dim
    # ).to(args.device)

    # process arguments that go into energyPredictor() function call

    # full_protein = PDBProtein(os.path.join(args.ori_data_path, data.src_protein_filename))
    # full_protein_pos = torch.from_numpy(full_protein.to_dict_atom()['pos'].astype(np.float32))

    # ori_x0 = args.ori_data_path
    # xt = ligand_pos
    # ori_x0 = xt + offset[batch_ligand]

    # full_batch_protein = torch.arange(n_data).repeat_interleave(len(full_protein_pos)).to(device)
    # full_batch_protein = batch_protein # from targetdiff obtain_x_t_values() func
    # full_protein_pos = batch.protein_pos # from x_t
    # batch_ligand = batch_ligand # from x_t

    # batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)

    # energy_drift_opt=config.sample.energy_drift

    # # call VanDerWaals evaluation with energyPredictor() function
    # energy_predictor = energyPredictor(full_protein_pos, ori_x0, full_batch_protein, batch_ligand, energy_drift_opt).to(args.device)

#####################################################
    
    # num_batch = int(np.ceil(num_samples / batch_size))
    
    # for i in tqdm(range(num_batch)):
    #     n_data = batch_size if i < num_batch - 1 else num_samples - batch_size * (num_batch - 1)

    #     if prior_mode == 'subpocket':
    #         # init ligand pos
    #         arm_pocket_sizes = [
    #             atom_num.get_space_size(data.protein_pos[data.pocket_atom_masks[arm_i]].detach().cpu().numpy())
    #             for arm_i in range(data.num_arms)]
    #         scaffold_pocket_size = atom_num.get_space_size(data.protein_pos.detach().cpu().numpy())
    #         arm_centers = [data.protein_pos[pocket_mask].mean(0) for pocket_mask in
    #                        data.pocket_atom_masks]  # [num_arms, 3]
    #         scaffold_center = data.protein_pos.mean(0)
    #         data.ligand_decomp_centers = torch.cat(arm_centers + [scaffold_center], dim=0)

    #         batch_data_list = []
    #         batch_init_pos = []
    #         ligand_num_atoms = []
    #         batch_decomp_ind = []
    #         for data_idx in range(n_data):
    #             n_atoms = 0
    #             init_ligand_pos, ligand_atom_mask = [], []
    #             for arm_i in range(data.num_arms):
    #                 if num_atoms_mode == 'prior':
    #                     arm_num_atoms = atom_num.sample_atom_num(arm_pocket_sizes[arm_i], arms_natoms_config).astype(
    #                         int)
    #                 elif num_atoms_mode == 'ref':
    #                     arm_num_atoms = int((data.ligand_atom_mask == arm_i).sum())
    #                 elif num_atoms_mode == 'ref_large':
    #                     inc = np.ceil(10 / (data.num_arms + 2))
    #                     arm_num_atoms = int((data.ligand_atom_mask == arm_i).sum().item() + inc)
    #                 else:
    #                     raise ValueError
    #                 init_arm_pos = arm_centers[arm_i] + torch.randn([arm_num_atoms, 3])
    #                 init_ligand_pos.append(init_arm_pos)
    #                 ligand_atom_mask += [arm_i] * arm_num_atoms
    #                 n_atoms += arm_num_atoms

    #             if num_atoms_mode == 'prior':
    #                 scaffold_num_atoms = atom_num.sample_atom_num(scaffold_pocket_size, scaffold_natoms_config).astype(
    #                     int)
    #             elif num_atoms_mode == 'ref':
    #                 scaffold_num_atoms = int((data.ligand_atom_mask == -1).sum())
    #             elif num_atoms_mode == 'ref_large':
    #                 inc = np.ceil(10 / (data.num_arms + 2)) * 2
    #                 scaffold_num_atoms = int((data.ligand_atom_mask == -1).sum().item() + inc)
    #             else:
    #                 raise ValueError
    #             init_scaffold_pos = scaffold_center + torch.randn([scaffold_num_atoms, 3])
    #             init_ligand_pos.append(init_scaffold_pos)
    #             ligand_atom_mask += [-1] * scaffold_num_atoms
    #             n_atoms += scaffold_num_atoms
    #             new_data = data.clone()
    #             new_data.ligand_atom_mask = torch.tensor(ligand_atom_mask, dtype=torch.long)
    #             new_data = init_transform(new_data)

    #             # init bond type
    #             if getattr(new_data, 'ligand_fc_bond_index') is not None:
    #                 if bond_prior_probs is not None:
    #                     new_data.ligand_fc_bond_type = torch.multinomial(torch.from_numpy(
    #                         bond_prior_probs.astype(np.float32)),
    #                         new_data.ligand_fc_bond_index.size(1), replacement=True)
    #                 else:
    #                     uniform_logits = torch.zeros(new_data.ligand_fc_bond_index.size(1), model.num_bond_classes)
    #                     new_data.ligand_fc_bond_type = log_sample_categorical(uniform_logits)
    #             batch_data_list.append(new_data)

    #             batch_init_pos.append(torch.cat(init_ligand_pos, dim=0))
    #             ligand_num_atoms.append(n_atoms)
    #             batch_decomp_ind.append(new_data.ligand_atom_mask.tolist())

    #         all_decomp_ind += batch_decomp_ind


    #     logger.info(f"ligand_num_atoms={ligand_num_atoms}")
    #     init_ligand_pos = torch.cat(batch_init_pos, dim=0).to(device)
    #     batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
    #     assert len(init_ligand_pos) == len(batch_ligand)

    #     # init ligand v
    #     if atom_prior_probs is not None:
    #         init_ligand_v = torch.multinomial(torch.from_numpy(
    #             atom_prior_probs.astype(np.float32)),
    #             len(batch_ligand), replacement=True).to(device)
    #     else:
    #         uniform_logits = torch.zeros(len(batch_ligand), model.num_classes).to(device)
    #         init_ligand_v = log_sample_categorical(uniform_logits)

    #     collate_exclude_keys = ['scaffold_prior', 'arms_prior']
    #     batch = Batch.from_data_list([d for d in batch_data_list], exclude_keys=collate_exclude_keys,
    #                                  follow_batch=FOLLOW_BATCH).to(device)
    #     batch_protein = batch.protein_element_batch
    #     batch_full_protein_pos = full_protein_pos.repeat(n_data, 1).to(device)
    #     full_batch_protein = torch.arange(n_data).repeat_interleave(len(full_protein_pos)).to(device)

    #     # batch.ligand_decomp_stds = torch.ones_like(batch.ligand_decomp_centers)
    #     if num_atoms_mode == 'stat':
    #         batch.ligand_decomp_stds = torch.cat(batch_noise_stds, dim=0).to(device)

    #     # logger.info(f"ligand prior centers={batch.ligand_decomp_centers} shape: {batch.ligand_decomp_centers.shape}")
    #     # logger.info(f"ligand prior stds   ={batch.ligand_decomp_stds} shape: {batch.ligand_decomp_stds.shape}")
    #     r = model.sample_diffusion(
    #         protein_pos=batch.protein_pos,
    #         protein_v=batch.protein_atom_feature.float(),
    #         batch_protein=batch_protein,
    #         protein_group_idx=batch.protein_decomp_group_idx,

    #         init_ligand_pos=init_ligand_pos,
    #         init_ligand_v=init_ligand_v,
    #         ligand_v_aux=batch.ligand_atom_aux_feature.float(),
    #         batch_ligand=batch_ligand,
    #         ligand_group_idx=batch.ligand_decomp_group_idx,
    #         ligand_atom_mask=None,

    #         prior_centers=batch.ligand_decomp_centers,
    #         prior_stds=batch.ligand_decomp_stds,
    #         prior_num_atoms=batch.ligand_decomp_num_atoms,
    #         batch_prior=batch.ligand_decomp_centers_batch,
    #         prior_group_idx=batch.prior_group_idx,

    #         ligand_fc_bond_index=getattr(batch, 'ligand_fc_bond_index', None),
    #         init_ligand_fc_bond_type=getattr(batch, 'ligand_fc_bond_type', None),
    #         batch_ligand_bond=getattr(batch, 'ligand_fc_bond_type_batch', None),
    #         ligand_decomp_batch=batch.ligand_decomp_mask,
    #         ligand_decomp_index=batch.ligand_atom_mask,

    #         num_steps=num_steps,
    #         center_pos_mode=center_pos_mode,
    #         energy_drift_opt=energy_drift_opt,

    #         full_protein_pos=batch_full_protein_pos,
    #         full_batch_protein=full_batch_protein
    #     )
    
    # # Initialize training components --> don't need because we're not training, only sampling
    # optimizer = utils_train.get_optimizer(config.train.optimizer, diffusion_model)
    # scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

###########################################################################################
    ### Inspired by sample_diffusion.py's sample_diffusion_ligand() function to obtain args for diffusion_model() forward pass ###

    # since we're using guidance, just load pre-trained model --> sampling only, not training

    logger = misc.get_logger('sampling')

    # Load config
    config = misc.load_config(args.config)
    logger.info(config)
    misc.seed_all(config.sample.seed)

    # Load checkpoint
    ckpt = torch.load(config.model.checkpoint, map_location=args.device)
    logger.info(f"Training Config: {ckpt['config']}")

    # Transforms
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = ckpt['config'].data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    transform = Compose([
        protein_featurizer,
        ligand_featurizer,
        trans.FeaturizeLigandBond(),
    ])

    # Load dataset
    dataset, subsets = get_dataset(
        config=ckpt['config'].data,
        transform=transform
    )
    train_set, test_set = subsets['train'], subsets['test']
    logger.info(f'Successfully load the dataset (size: {len(test_set)})!')

    # Load Pretrained Model
    diffusion_model = ScorePosNet3D(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim
    ).to(args.device)
    diffusion_model.load_state_dict(ckpt['model'])
    logger.info(f'Successfully load the model! {config.model.checkpoint}')

    data = test_set[args.data_id]

# ---------------------------------------------
    '''
    generated_molecules_x_t = {
        protein_pos
        protein_v
        batch_protein
        init_ligand_pos
        init_ligand_v
        batch_ligand
    }
    '''
    # generated_molecules_x_t, time_list = obtain_x_t_values(config, diffusion_model, data, config.sample.num_samples, batch_size=args.batch_size) # call func
    pred_pos, pred_v, pred_pos_traj, pred_v_traj, time_list = obtain_x_t_values(config, diffusion_model, data, config.sample.num_samples, batch_size=args.batch_size)

# # Save Output into File
#     print("out_generated_mol: " + str(generated_molecules_x_t) + ", " + "time_list: " + str(time_list))

#     result = generated_molecules_x_t
#     result['time_list'] = time_list

#     result_path = args.result_path
#     os.makedirs(result_path, exist_ok=True)
#     shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
#     torch.save(result, os.path.join(result_path, f'result_{args.data_id}.pt'))

#     data = torch.load('../targetdiff/outputs/result_1.pt')
#     print(f"PT FILE DATA: {data}")
#     if isinstance(data, dict):
#         for key, value in data.items():
#             print(f"Key: {key}, Type: {type(value)}")
#             if isinstance(value, torch.Tensor):
#                 print(value.shape)
#                 print(value)
    result = {
        'data': data,
        'pred_ligand_pos': pred_pos,
        'pred_ligand_v': pred_v,
        'pred_ligand_pos_traj': pred_pos_traj,
        'pred_ligand_v_traj': pred_v_traj,
        'time': time_list
    }
    logger.info('Sample done!')

    result_path = args.result_path
    os.makedirs(result_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
    torch.save(result, os.path.join(result_path, f'result_{args.data_id}.pt'))

###########################################################################################





####### energy function #######

# def update_qt(self, data):
#     # input  many s <bz, S>  anction <bz, M, A>,
#     s = data['s'] # condition (e.g. protein pocket amino acid sequence)
#     a = data['a'] # real actions taken in RL
#     fake_a = data['fake_a'] # fake or sampled actions in RL
#     ########## q0 same as q_psi in paper #########
#     ########## qt is the f_phi in paper #########
#     energy = self.q0_target(fake_a, torch.stack([s]*fake_a.shape[1], axis=1)).detach().squeeze() ##### replace this line with heuristic (e.g. Van Der Waals) to select most relevant molecules in binding pocket
    
#     self.all_mean = torch.mean(energy, dim=-1).detach().cpu().squeeze().numpy() # mean of energy values
#     self.all_std = torch.std(energy, dim=-1).detach().cpu().squeeze().numpy() # std of energy values

#     # if self.args.method == "mse":
#     #     random_t = torch.rand(a.shape[0], device=s.device) * (1. - 1e-3) + 1e-3
#     #     z = torch.randn_like(a)
#     #     alpha_t, std = schedule.marginal_prob_std(random_t)
#     #     perturbed_a = a * alpha_t[..., None] + z * std[..., None]

#     #     # calculate sample based baselines
#     #     # sample_based_baseline = torch.max(energy, dim=-1, keepdim=True)[0]  #<bz , 1>
#     #     sample_based_baseline = 0.0
#     #     self.debug_used = (self.q0_target(a, s).detach() * self.alpha - sample_based_baseline * self.alpha).detach().cpu().squeeze().numpy()
#     #     loss = torch.mean((self.qt(perturbed_a, random_t, s) - self.q0_target(a, s).detach() * self.alpha + sample_based_baseline * self.alpha)**2)
#     # elif self.args.method == "emse":
#     #     random_t = torch.rand(a.shape[0], device=s.device) * (1. - 1e-3) + 1e-3
#     #     z = torch.randn_like(a)
#     #     alpha_t, std = schedule.marginal_prob_std(random_t)
#     #     perturbed_a = a * alpha_t[..., None] + z * std[..., None]

#     #     # calculate sample based baselines
#     #     # sample_based_baseline = (torch.logsumexp(energy*self.alpha, dim=-1, keepdim=True)- np.log(energy.shape[1])) /self.alpha   #<bz , 1>
#     #     sample_based_baseline = torch.max(energy, dim=-1, keepdim=True)[0]  #<bz , 1>
#     #     self.debug_used = (self.q0_target(a, s).detach() * self.alpha - sample_based_baseline * self.alpha).detach().cpu().squeeze().numpy()
#     #     def unlinear_func(value, alpha, clip=False):
#     #         if clip:
#     #             return torch.exp(torch.clamp(value*alpha, -100, 4.5))
#     #         else:
#     #             return torch.exp(value*alpha)
#     #     loss = torch.mean((unlinear_func(self.qt(perturbed_a, random_t, s), 1.0, clip=True) - unlinear_func(self.q0_target(a, s).detach() - sample_based_baseline, self.alpha, clip=True))**2)
#     # elif self.args.method == "CEP"
#     if self.args.method == "CEP":
#         # fake_a = a^(j) in Eq. 19 of paper, alpha_t, std = , x0_data_energy = , xt_model_energy = , self.qt = 
#         # CEP guidance method, as proposed in the paper
#         # Process: 
#         # 1) computes the energy
#         # 2) perturbs the fake actions
#         # 3) calculates the model's energy for perturbed actions
#         # 4) computes the loss using softmax and log-softmax functions. 
#         # Finally, it performs a gradient descent step to update the model parameters and returns the computed loss.
#         logsoftmax = nn.LogSoftmax(dim=1)
#         softmax = nn.Softmax(dim=1)
        
#         x0_data_energy = energy * self.alpha # scale energy by factor alpha, where alpha = schedule of diffusion model/injected noise schedule (from equation 42 in CEP)
#         # random_t = torch.rand((fake_a.shape[0], fake_a.shape[1]), device=s.device) * (1. - 1e-3) + 1e-3
#         random_t = torch.rand((fake_a.shape[0], ), device=s.device) * (1. - 1e-3) + 1e-3
#         random_t = torch.stack([random_t] * fake_a.shape[1], dim=1)
#         z = torch.randn_like(fake_a) # random noise from normal distribution for diffusion process
#         alpha_t, std = schedule.marginal_prob_std(random_t)
#         perturbed_fake_a = fake_a * alpha_t[..., None] + z * std[..., None] # sample with injected noise
#         xt_model_energy = self.qt(perturbed_fake_a, random_t, torch.stack([s]*fake_a.shape[1] ,axis=1)).squeeze() # energy computed by the model for the perturbed fake actions, given the stacked states
#         # Guidance in Loss Calculation: In the loss calculation, p_label (soft targets) guides the model to adjust its parameters so that the predicted energy values (xt_model_energy) align with the expected distribution of optimal actions. 
#         # The logsoftmax of the predicted energies ensures that the model is encouraged to increase the probability of actions that have higher expected returns, according to the soft targets.
#         p_label = softmax(x0_data_energy)
#         self.debug_used = torch.flatten(p_label).detach().cpu().numpy()
#         loss = -torch.mean(torch.sum(p_label * logsoftmax(xt_model_energy), axis=-1))  #  <bz,M>
#     else:
#         raise NotImplementedError

# # update_qt is a Neural Network which is trained to learn f_phi
#     self.qt_optimizer.zero_grad(set_to_none=True)
#     loss.backward()
#     self.qt_optimizer.step()

#     return loss.detach().cpu().numpy()


# def train_critic(args, score_model, data_loader, start_epoch=0):
#     def datas_():
#         while True:
#             yield from data_loader
#     datas = datas_()
#     n_epochs = 100
#     tqdm_epoch = tqdm.trange(start_epoch, n_epochs)
#     evaluation_inerval = 4
#     save_interval = 20

#     for epoch in tqdm_epoch:
#         avg_loss = 0.
#         num_items = 0
#         for _ in range(10000):
#             data = next(datas)
#             data = {k: d.to(args.device) for k, d in data.items()}
#             if (epoch < 50):
#                 score_model.q[0].update_q0(data) # first 50 epochs for RL only, using update_q0 which is training q_psi
#             loss2 = score_model.q[0].update_qt(data) # start using update_qt which is training f_phi
#             avg_loss += loss2 # TAKE THIS AVERAGE ENERGY LOSS HERE AND APPEND IT TO THE END OF TARGETDIFF COST FUNCTION
#             num_items += 1
#         tqdm_epoch.set_description('Average Loss: {:5f}'.format(avg_loss / num_items))
#         if (epoch % evaluation_inerval == (evaluation_inerval -1)) or epoch==0: # periodically evaluate the model
#             for guidance_scale in args.s: # s = guidance scale, beta also adjusts guidance. Both have to be used together for image synthesis and RL. Only changing beta is sufficient for 2D experiments
#                 score_model.q[0].guidance_scale = guidance_scale # guidance scale is the weight of guidance similar to temperature (look at Part G of CEP's SI)

#                 envs = args.eval_func(score_model.select_actions) # evaluate model's actions in mujoco RL environment
#                 mean = np.mean([envs[i].buffer_return for i in range(args.seed_per_evaluation)])
#                 std = np.std([envs[i].buffer_return for i in range(args.seed_per_evaluation)])

#                 args.writer.add_scalar("eval/rew{}".format(guidance_scale), mean, global_step=epoch)
#                 args.writer.add_scalar("eval/std{}".format(guidance_scale), std, global_step=epoch)
#             score_model.q[0].guidance_scale = 1.0 # reset guidance scale

#         if args.save_model and ((epoch % save_interval == (save_interval - 1)) or epoch==0):
#             torch.save(score_model.q[0].state_dict(), os.path.join("./models_rl", str(args.expid), "critic_ckpt{}.pth".format(epoch+1)))
#         args.writer.add_scalar("critic/loss", avg_loss / num_items, global_step=epoch)
#         data_p = [0, 10, 25, 50, 75, 90, 100]
#         if args.debug:
#             args.writer.add_scalars("target/mean", {str(p): d for p, d in zip(data_p, np.percentile(score_model.q[0].all_mean, data_p))}, global_step=epoch)
#             args.writer.add_scalars("target/std", {str(p): d for p, d in zip(data_p, np.percentile(score_model.q[0].all_std, data_p))}, global_step=epoch)
#             args.writer.add_scalars("target/debug", {str(p): d for p, d in zip(data_p, np.percentile(score_model.q[0].debug_used, data_p))}, global_step=epoch)