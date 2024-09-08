import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_sum, scatter_mean
from tqdm.auto import tqdm

from models.common import compose_context, ShiftedSoftplus
from models.egnn import EGNN
from models.uni_transformer import UniTransformerO2TwoUpdateGeneral

import json
import plotly.graph_objects as go
import webbrowser
import os

from torch.profiler import profile, record_function, ProfilerActivity

import torch
import matplotlib.pyplot as plt
import time
import os

import math

# Initialize lists to store memory values over time
timestamps = []
total_memory = []
reserved_memory = []
allocated_memory = []
free_memory = []

def update_gpu_memory():
    # Get the current timestamp
    current_time = time.time()
    
    # Get GPU memory properties
    t = torch.cuda.get_device_properties(0).total_memory
    r = torch.cuda.memory_reserved(0)
    a = torch.cuda.memory_allocated(0)
    f = r - a  # free inside reserved

    # Append the current memory values and timestamp to the lists
    timestamps.append(current_time)
    total_memory.append(t)
    reserved_memory.append(r)
    allocated_memory.append(a)
    free_memory.append(f)
    
def plot_gpu_memory(timestamps, total_memory, reserved_memory, allocated_memory, free_memory):
    # Plot the memory usage over time
    plt.figure(figsize=(10, 5))
    plt.plot(timestamps, total_memory, label='Total Memory')
    plt.plot(timestamps, reserved_memory, label='Reserved Memory')
    plt.plot(timestamps, allocated_memory, label='Allocated Memory')
    plt.plot(timestamps, free_memory, label='Free Inside Reserved')
    
    plt.xlabel('Time (s)')
    plt.ylabel('Memory (bytes)')
    plt.legend()
    plt.title('GPU Memory Usage Over Time')
    
    # Save the plot to a file
    plot_filename = f"gpu_memory.png"
    plt.savefig(plot_filename)
    plt.close()  # Close the plot to free up memory
    
    # Print the current memory values
    print(f"Plot saved as: {plot_filename}")
    print(f"Total Memory: {total_memory[-1]}")
    print(f"Reserved Memory: {reserved_memory[-1]}")
    print(f"Free Outside Reserved: {total_memory[-1] - reserved_memory[-1]}")
    print(f"Allocated Memory: {allocated_memory[-1]}")
    print(f"Free Inside Reserved: {free_memory[-1]}")

def plot_gradients_over_time(gradient_times, gradient_list, gradient_after_activation_times, gradient_list_after_activation):
    """
    Plots the norm of gradients over time and saves the plot as a PNG file.
    
    Parameters:
    timestamps (list): List of timestamps (x-axis values) for the original gradients.
    gradients (list): List of gradient tensors (y-axis values) for the original gradients.
    gradient_after_activation_times (list): List of timestamps for gradients after activation.
    gradient_list_after_activation (list): List of gradient tensors after activation.
    """
    # Convert gradients to CPU and numpy if needed
    gradients_cpu = [g.cpu().numpy() if isinstance(g, torch.Tensor) else g for g in gradient_list]
    gradients_after_activation_cpu = [g.cpu().numpy() if isinstance(g, torch.Tensor) else g for g in gradient_list_after_activation]

    # Compute the norm for each gradient tensor
    gradients_norm = [np.linalg.norm(g.flatten()) for g in gradients_cpu]
    gradients_after_activation_norm = [np.linalg.norm(g.flatten()) for g in gradients_after_activation_cpu]

    # Create the plot
    plt.figure(figsize=(10, 5))

    # Plot the original gradients
    plt.plot(gradient_times, gradients_norm, label='Gradient Norm', color='blue', marker='o')

    # Plot the gradients after activation in a different color
    plt.plot(gradient_after_activation_times, gradients_after_activation_norm, label='Gradient Norm After Activation', color='red', marker='x')

    # Add labels and title
    plt.xlabel('Time (s)')
    plt.ylabel('Gradient Norm')
    plt.title('Gradient Norm Over Time')
    plt.legend()

    # Save the plot to a PNG file
    plot_filename = "gradients_over_time.png"
    plt.savefig(plot_filename)
    plt.close()  # Close the plot to free up memory
    
    print(f"Plot saved as: {plot_filename}")

def get_refine_net(refine_net_type, config):
    if refine_net_type == 'uni_o2':
        refine_net = UniTransformerO2TwoUpdateGeneral(
            num_blocks=config.num_blocks,
            num_layers=config.num_layers,
            hidden_dim=config.hidden_dim,
            n_heads=config.n_heads,
            k=config.knn,
            edge_feat_dim=config.edge_feat_dim,
            num_r_gaussian=config.num_r_gaussian,
            num_node_types=config.num_node_types,
            act_fn=config.act_fn,
            norm=config.norm,
            cutoff_mode=config.cutoff_mode,
            ew_net_type=config.ew_net_type,
            num_x2h=config.num_x2h,
            num_h2x=config.num_h2x,
            r_max=config.r_max,
            x2h_out_fc=config.x2h_out_fc,
            sync_twoup=config.sync_twoup
        )
    elif refine_net_type == 'egnn':
        refine_net = EGNN(
            num_layers=config.num_layers,
            hidden_dim=config.hidden_dim,
            edge_feat_dim=config.edge_feat_dim,
            num_r_gaussian=1,
            k=config.knn,
            cutoff_mode=config.cutoff_mode
        )
    else:
        raise ValueError(refine_net_type)
    return refine_net


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (
                np.linspace(
                    beta_start ** 0.5,
                    beta_end ** 0.5,
                    num_diffusion_timesteps,
                    dtype=np.float64,
                )
                ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = (alphas_cumprod[1:] / alphas_cumprod[:-1])

    alphas = np.clip(alphas, a_min=0.001, a_max=1.)

    # Use sqrt of this, so the alpha in our paper is the alpha_sqrt from the
    # Gaussian diffusion in Ho et al.
    alphas = np.sqrt(alphas)
    return alphas


def get_distance(pos, edge_index):
    return (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=-1)


def to_torch_const(x):
    x = torch.from_numpy(x).float()
    x = nn.Parameter(x, requires_grad=False)
    return x


# def center_pos(protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein'):
#     if mode == 'none':
#         offset = 0.
#         pass
#     elif mode == 'protein':
#         offset = scatter_mean(protein_pos, batch_protein, dim=0)
#         protein_pos = protein_pos - offset[batch_protein]
#         ligand_pos = ligand_pos - offset[batch_ligand]
#     else:
#         raise NotImplementedError
#     return protein_pos, ligand_pos, offset

def center_pos(protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein'):
    if mode == 'none':
        offset = 0.
    elif mode == 'protein':
        # Calculate the mean offset for protein positions
        offset = scatter_mean(protein_pos, batch_protein, dim=0)
        
        # Ensure offset is a new tensor to avoid modifying the original
        offset = offset.clone()

        # Expand offsets for protein and ligand positions
        offset_expanded_protein = offset[batch_protein].clone()
        offset_expanded_ligand = offset[batch_ligand].clone()

        # Compute centered positions without in-place operations
        centered_protein_pos = protein_pos - offset_expanded_protein
        centered_ligand_pos = ligand_pos - offset_expanded_ligand
        
        print(f"offset.grad: {offset.grad}")
        print(f"centered_protein_pos grad: {centered_protein_pos.grad}")
        print(f"centered_ligand_pos grad: {centered_ligand_pos.grad}")
    else:
        raise NotImplementedError
    return centered_protein_pos, centered_ligand_pos, offset



# %% categorical diffusion related
def index_to_log_onehot(x, num_classes):
    assert x.max().item() < num_classes, f'Error: {x.max().item()} >= {num_classes}'
    x_onehot = F.one_hot(x, num_classes)
    # permute_order = (0, -1) + tuple(range(1, len(x.size())))
    # x_onehot = x_onehot.permute(permute_order)
    log_x = torch.log(x_onehot.float().clamp(min=1e-30))
    return log_x


def log_onehot_to_index(log_x):
    return log_x.argmax(1)


def categorical_kl(log_prob1, log_prob2):
    kl = (log_prob1.exp() * (log_prob1 - log_prob2)).sum(dim=1)
    return kl


def log_categorical(log_x_start, log_prob):
    return (log_x_start.exp() * log_prob).sum(dim=1)


def normal_kl(mean1, logvar1, mean2, logvar2):
    """
    KL divergence between normal distributions parameterized by mean and log-variance.
    """
    kl = 0.5 * (-1.0 + logvar2 - logvar1 + torch.exp(logvar1 - logvar2) + (mean1 - mean2) ** 2 * torch.exp(-logvar2))
    return kl.sum(-1)


def log_normal(values, means, log_scales):
    var = torch.exp(log_scales * 2)
    log_prob = -((values - means) ** 2) / (2 * var) - log_scales - np.log(np.sqrt(2 * np.pi))
    return log_prob.sum(-1)


def log_sample_categorical(logits):
    uniform = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
    sample_index = (gumbel_noise + logits).argmax(dim=-1)
    # sample_onehot = F.one_hot(sample, self.num_classes)
    # log_sample = index_to_log_onehot(sample, self.num_classes)
    return sample_index


def log_1_min_a(a):
    return np.log(1 - np.exp(a) + 1e-40)


def log_add_exp(a, b):
    maximum = torch.max(a, b)
    return maximum + torch.log(torch.exp(a - maximum) + torch.exp(b - maximum))


# %%


# Time embedding
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# Model
class ScorePosNet3D(nn.Module):

    def __init__(self, config, protein_atom_feature_dim, ligand_atom_feature_dim):
        super().__init__()
        self.config = config

        # variance schedule
        self.model_mean_type = config.model_mean_type  # ['noise', 'C0']
        self.loss_v_weight = config.loss_v_weight
        # self.v_mode = config.v_mode
        # assert self.v_mode == 'categorical'
        # self.v_net_type = getattr(config, 'v_net_type', 'mlp')
        # self.bond_loss = getattr(config, 'bond_loss', False)
        # self.bond_net_type = getattr(config, 'bond_net_type', 'pre_att')
        # self.loss_bond_weight = getattr(config, 'loss_bond_weight', 0.)
        # self.loss_non_bond_weight = getattr(config, 'loss_non_bond_weight', 0.)

        self.sample_time_method = config.sample_time_method  # ['importance', 'symmetric']
        # self.loss_pos_type = config.loss_pos_type  # ['mse', 'kl']
        # print(f'Loss pos mode {self.loss_pos_type} applied!')
        # print(f'Loss bond net type: {self.bond_net_type} '
        #       f'bond weight: {self.loss_bond_weight} non bond weight: {self.loss_non_bond_weight}')

        if config.beta_schedule == 'cosine':
            alphas = cosine_beta_schedule(config.num_diffusion_timesteps, config.pos_beta_s) ** 2
            # print('cosine pos alpha schedule applied!')
            betas = 1. - alphas
        else:
            betas = get_beta_schedule(
                beta_schedule=config.beta_schedule,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                num_diffusion_timesteps=config.num_diffusion_timesteps,
            )
            alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        self.betas = to_torch_const(betas)
        self.num_timesteps = self.betas.size(0)
        self.alphas_cumprod = to_torch_const(alphas_cumprod)
        self.alphas_cumprod_prev = to_torch_const(alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = to_torch_const(np.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod = to_torch_const(np.sqrt(1. - alphas_cumprod))
        self.sqrt_recip_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod))
        self.sqrt_recipm1_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.posterior_mean_c0_coef = to_torch_const(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.posterior_mean_ct_coef = to_torch_const(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))
        # log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.posterior_var = to_torch_const(posterior_variance)
        self.posterior_logvar = to_torch_const(np.log(np.append(self.posterior_var[1], self.posterior_var[1:])))

        # atom type diffusion schedule in log space
        if config.v_beta_schedule == 'cosine':
            alphas_v = cosine_beta_schedule(self.num_timesteps, config.v_beta_s)
            # print('cosine v alpha schedule applied!')
        else:
            raise NotImplementedError
        log_alphas_v = np.log(alphas_v)
        log_alphas_cumprod_v = np.cumsum(log_alphas_v)
        self.log_alphas_v = to_torch_const(log_alphas_v)
        self.log_one_minus_alphas_v = to_torch_const(log_1_min_a(log_alphas_v))
        self.log_alphas_cumprod_v = to_torch_const(log_alphas_cumprod_v)
        self.log_one_minus_alphas_cumprod_v = to_torch_const(log_1_min_a(log_alphas_cumprod_v))

        self.register_buffer('Lt_history', torch.zeros(self.num_timesteps))
        self.register_buffer('Lt_count', torch.zeros(self.num_timesteps))

        # model definition
        self.hidden_dim = config.hidden_dim
        self.num_classes = ligand_atom_feature_dim
        if self.config.node_indicator:
            emb_dim = self.hidden_dim - 1
        else:
            emb_dim = self.hidden_dim

        # atom embedding
        self.protein_atom_emb = nn.Linear(protein_atom_feature_dim, emb_dim)

        # center pos
        self.center_pos_mode = config.center_pos_mode  # ['none', 'protein']

        # time embedding
        self.time_emb_dim = config.time_emb_dim
        self.time_emb_mode = config.time_emb_mode  # ['simple', 'sin']
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + 1, emb_dim)
            elif self.time_emb_mode == 'sin':
                self.time_emb = nn.Sequential(
                    SinusoidalPosEmb(self.time_emb_dim),
                    nn.Linear(self.time_emb_dim, self.time_emb_dim * 4),
                    nn.GELU(),
                    nn.Linear(self.time_emb_dim * 4, self.time_emb_dim)
                )
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + self.time_emb_dim, emb_dim)
            else:
                raise NotImplementedError
        else:
            self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim, emb_dim)

        self.refine_net_type = config.model_type
        self.refine_net = get_refine_net(self.refine_net_type, config)
        self.v_inference = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(self.hidden_dim, ligand_atom_feature_dim),
        )

    def forward(self, protein_pos, protein_v, batch_protein, init_ligand_pos, init_ligand_v, batch_ligand,
                    time_step=None, return_all=False, fix_x=False):
        # print(f"Device info:")
        # print(f"protein_pos device: {protein_pos.device}")
        # print(f"protein_v device: {protein_v.device}")
        # print(f"batch_protein device: {batch_protein.device}")
        # print(f"init_ligand_pos device: {init_ligand_pos.device}")
        # print(f"init_ligand_v device: {init_ligand_v.device}")
        # print(f"batch_ligand device: {batch_ligand.device}")

        print(f"enable forward: {torch.is_grad_enabled()}")

        # print(f"forward 1 protein_pos requires grad: {protein_pos.requires_grad}")
        # print(f"forward 1 protein_v requires grad: {protein_v.requires_grad}")
        # print(f"forward 1 batch_protein requires grad: {batch_protein.requires_grad}")
        # print(f"forward 1 init_ligand_pos requires grad: {init_ligand_pos.requires_grad}")
        # print(f"forward 1 init_ligand_v requires grad: {init_ligand_v.requires_grad}")
        # print(f"forward 1 batch_ligand requires grad: {batch_ligand.requires_grad}")

        # Ensure init_ligand_v is of type torch.long but do not affect gradients here
        init_ligand_v_long = init_ligand_v.to(torch.long)

        # One-hot encoding is applied separately --> to avoid breaking gradient graph
        init_ligand_v_one_hot = F.one_hot(init_ligand_v_long, self.num_classes).float()
        
        # # Ensure gradients are enabled for tensors that need them
        # init_ligand_v_one_hot.requires_grad_(True)

        # Process time embeddings if needed
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                input_ligand_feat = torch.cat([
                    init_ligand_v_one_hot,
                    (time_step / self.num_timesteps)[batch_ligand].unsqueeze(-1)
                ], -1)
            elif self.time_emb_mode == 'sin':
                time_feat = self.time_emb(time_step)
                input_ligand_feat = torch.cat([init_ligand_v_one_hot, time_feat], -1)
            else:
                raise NotImplementedError
        else:
            input_ligand_feat = init_ligand_v_one_hot

        # Ensure protein and ligand embeddings
        h_protein = self.protein_atom_emb(protein_v)
        init_ligand_h = self.ligand_atom_emb(input_ligand_feat)

        if self.config.node_indicator:
            h_protein = torch.cat([h_protein, torch.zeros(len(h_protein), 1).to(h_protein)], -1)
            init_ligand_h = torch.cat([init_ligand_h, torch.ones(len(init_ligand_h), 1).to(h_protein)], -1)

        print(f"forward 2 protein_pos requires grad: {protein_pos.requires_grad}")
        print(f"forward 2 protein_v requires grad: {protein_v.requires_grad}")
        print(f"forward 2 batch_protein requires grad: {batch_protein.requires_grad}")
        print(f"forward 2 init_ligand_pos requires grad: {init_ligand_pos.requires_grad}")
        print(f"forward 2 init_ligand_v requires grad: {init_ligand_v.requires_grad}")
        print(f"forward 2 batch_ligand requires grad: {batch_ligand.requires_grad}")

        # Combine context
        h_all, pos_all, batch_all, mask_ligand = compose_context( 
            h_protein=h_protein, 
            h_ligand=init_ligand_h,
            pos_protein=protein_pos,
            pos_ligand=init_ligand_pos,
            batch_protein=batch_protein,
            batch_ligand=batch_ligand,
        )

        print(f"h_all_requires_grad: {h_all.requires_grad}")
        print(f"pos_all_requires_grad: {pos_all.requires_grad}")
        print(f"batch_all_requires_grad: {batch_all.requires_grad}")
        print(f"mask_ligand_requires_grad: {mask_ligand.requires_grad}")
###############
        # pos_all.sum().backward()
        # print(f"forward2 init_ligand_pos.grad: {init_ligand_pos.grad}")
###############
        # print(f"h_all: {len(h_all)} tensors")
        # for i, h_tensor in enumerate(h_all):
        #     print(f"h_all[{i}] shape: {h_tensor.shape}")

        # print(f"pos_all: {len(pos_all)} tensors")
        # for i, pos_tensor in enumerate(pos_all):
        #     print(f"pos_all[{i}] shape: {pos_tensor.shape}")

        print(f"mask_ligand shape: {mask_ligand.shape}")
        print(f"batch_all shape: {batch_all.shape}")

        # Refine net call

        # print(f"h_all: {h_all}")
        # print(f"pos_all: {pos_all}")
        # print(f"mask_ligand: {mask_ligand}")
        # print(f"batch_all: {batch_all}")
        # print(f"return_all: {return_all}")
        # print(f"fix_x: {fix_x}")
        outputs = self.refine_net(h_all, pos_all, mask_ligand, batch_all, return_all=return_all, fix_x=fix_x)
        # print(f"outputs: {outputs}")
        final_pos, final_h = outputs['x'], outputs['h']
        final_ligand_pos, final_ligand_h = final_pos[mask_ligand], final_h[mask_ligand]
        final_ligand_v = self.v_inference(final_ligand_h)

        preds = {
            'pred_ligand_pos': final_ligand_pos,
            'pred_ligand_v': final_ligand_v,
            'final_h': final_h,
            'final_ligand_h': final_ligand_h
        }
        if return_all:
            final_all_pos, final_all_h = outputs['all_x'], outputs['all_h']
            final_all_ligand_pos = [pos[mask_ligand] for pos in final_all_pos]
            final_all_ligand_v = [self.v_inference(h[mask_ligand]) for h in final_all_h]
            preds.update({
                'layer_pred_ligand_pos': final_all_ligand_pos,
                'layer_pred_ligand_v': final_all_ligand_v
            })

        print(f"forward 4 protein_pos requires grad: {protein_pos.requires_grad}")
        print(f"forward 4 protein_v requires grad: {protein_v.requires_grad}")
        print(f"forward 4 batch_protein requires grad: {batch_protein.requires_grad}")
        print(f"forward 4 init_ligand_pos requires grad: {init_ligand_pos.requires_grad}")
        print(f"forward 4 init_ligand_v requires grad: {init_ligand_v.requires_grad}")
        print(f"forward 4 batch_ligand requires grad: {batch_ligand.requires_grad}")

        return preds


    # atom type diffusion process
    def q_v_pred_one_timestep(self, log_vt_1, t, batch):
        # q(vt | vt-1)
        log_alpha_t = extract(self.log_alphas_v, t, batch)
        log_1_min_alpha_t = extract(self.log_one_minus_alphas_v, t, batch)

        # alpha_t * vt + (1 - alpha_t) 1 / K
        log_probs = log_add_exp(
            log_vt_1 + log_alpha_t,
            log_1_min_alpha_t - np.log(self.num_classes)
        )
        return log_probs

    def q_v_pred(self, log_v0, t, batch):
        # compute q(vt | v0)
        log_cumprod_alpha_t = extract(self.log_alphas_cumprod_v, t, batch)
        log_1_min_cumprod_alpha = extract(self.log_one_minus_alphas_cumprod_v, t, batch)

        log_probs = log_add_exp(
            log_v0 + log_cumprod_alpha_t,
            log_1_min_cumprod_alpha - np.log(self.num_classes)
        )
        return log_probs

    def q_v_sample(self, log_v0, t, batch):
        log_qvt_v0 = self.q_v_pred(log_v0, t, batch)
        sample_index = log_sample_categorical(log_qvt_v0)
        log_sample = index_to_log_onehot(sample_index, self.num_classes)
        return sample_index, log_sample

    # atom type generative process
    def q_v_posterior(self, log_v0, log_vt, t, batch):
        # q(vt-1 | vt, v0) = q(vt | vt-1, x0) * q(vt-1 | x0) / q(vt | x0)
        t_minus_1 = t - 1
        # Remove negative values, will not be used anyway for final decoder
        t_minus_1 = torch.where(t_minus_1 < 0, torch.zeros_like(t_minus_1), t_minus_1)
        log_qvt1_v0 = self.q_v_pred(log_v0, t_minus_1, batch)
        unnormed_logprobs = log_qvt1_v0 + self.q_v_pred_one_timestep(log_vt, t, batch)
        log_vt1_given_vt_v0 = unnormed_logprobs - torch.logsumexp(unnormed_logprobs, dim=-1, keepdim=True)
        return log_vt1_given_vt_v0

    def kl_v_prior(self, log_x_start, batch):
        num_graphs = batch.max().item() + 1
        log_qxT_prob = self.q_v_pred(log_x_start, t=[self.num_timesteps - 1] * num_graphs, batch=batch)
        log_half_prob = -torch.log(self.num_classes * torch.ones_like(log_qxT_prob))
        kl_prior = categorical_kl(log_qxT_prob, log_half_prob)
        kl_prior = scatter_mean(kl_prior, batch, dim=0)
        return kl_prior
    
    # predicts original clean atom positions (x0) from noise (eps) is added in diffusion
    # xt = current noisy ligand positions
    # eps = noise added to data
    # t = current time step
    # batch = param used to index into data for each batch in batch-processing
    def _predict_x0_from_eps(self, xt, eps, t, batch): 
        print("recip: "+ str(self.sqrt_recip_alphas_cumprod.shape))
        # print(self.sqrt_recip_alphas_cumprod)
        print("recipm1: " + str(self.sqrt_recipm1_alphas_cumprod.shape))
        # self.sqrt_recip_alphas_cumprod = torch.tensor([1.0, 0.5, 0.1])  # Example values
        # self.sqrt_recipm1_alphas_cumprod = torch.tensor([0.9, 0.4, 0.2])  #
        print(f"t: {t}, batch: {batch}")

        ''' 
        eps is a dict, the result of the forward pass of the ScorePosNet3D model
        eps = {
        'pred_ligand_pos': Positions of the ligand atoms.
        'pred_ligand_v': Velocities of the ligand atoms.
        'final_h': Final hidden states from the model.
        'final_ligand_h': Final hidden states for the ligand atoms.
        'layer_pred_ligand_pos' (if return_all is True): Positions of the ligand atoms at different layers.
        'layer_pred_ligand_v' (if return_all is True): Velocities of the ligand atoms at different layers.
        }
        '''
        pos0_from_e = extract(self.sqrt_recip_alphas_cumprod, t, batch=0) * xt - \
                      extract(self.sqrt_recipm1_alphas_cumprod, t, batch=0) * eps
        return pos0_from_e

    # def _predict_x0_from_eps(self, xt, eps, t, batch): 
    #     print("recip: "+ str(self.sqrt_recip_alphas_cumprod.shape))
    #     print(self.sqrt_recip_alphas_cumprod)
    #     print("recipm1: " + str(self.sqrt_recipm1_alphas_cumprod.shape))
    #     # self.sqrt_recip_alphas_cumprod = torch.tensor([1.0, 0.5, 0.1])  # Example values
    #     # self.sqrt_recipm1_alphas_cumprod = torch.tensor([0.9, 0.4, 0.2])  #
    #     print(f"t: {t}, batch: {batch}")

    #     xt_tensor = xt['init_ligand_pos']
    #     eps_tensor = eps['pred_ligand_pos']

    #     print("xt_tensor type: ", type(xt_tensor))
    #     print("xt_tensor shape: ", xt_tensor.shape)
    #     print("eps type: ", type(eps))
    #     print("eps shape: ", eps_tensor.shape)

    #     ''' 
    #     eps is a dict, the result of the forward pass of the ScorePosNet3D model
    #     eps = {
    #     'pred_ligand_pos': Positions of the ligand atoms.
    #     'pred_ligand_v': Velocities of the ligand atoms.
    #     'final_h': Final hidden states from the model.
    #     'final_ligand_h': Final hidden states for the ligand atoms.
    #     'layer_pred_ligand_pos' (if return_all is True): Positions of the ligand atoms at different layers.
    #     'layer_pred_ligand_v' (if return_all is True): Velocities of the ligand atoms at different layers.
    #     }
    #     '''

    #     pos0_from_e = extract(self.sqrt_recip_alphas_cumprod, t, batch=0) * xt_tensor - \
    #                   extract(self.sqrt_recipm1_alphas_cumprod, t, batch=0) * eps_tensor
    #     return pos0_from_e

    def q_pos_posterior(self, x0, xt, t, batch):
        # Compute the mean and variance of the diffusion posterior q(x_{t-1} | x_t, x_0)
        pos_model_mean = extract(self.posterior_mean_c0_coef, t, batch) * x0 + \
                         extract(self.posterior_mean_ct_coef, t, batch) * xt
        return pos_model_mean

    def kl_pos_prior(self, pos0, batch):
        num_graphs = batch.max().item() + 1
        a_pos = extract(self.alphas_cumprod, [self.num_timesteps - 1] * num_graphs, batch)  # (num_ligand_atoms, 1)
        pos_model_mean = a_pos.sqrt() * pos0
        pos_log_variance = torch.log((1.0 - a_pos).sqrt())
        kl_prior = normal_kl(torch.zeros_like(pos_model_mean), torch.zeros_like(pos_log_variance),
                             pos_model_mean, pos_log_variance)
        kl_prior = scatter_mean(kl_prior, batch, dim=0)
        return kl_prior

    def sample_time(self, num_graphs, device, method):
        if method == 'importance':
            if not (self.Lt_count > 10).all():
                return self.sample_time(num_graphs, device, method='symmetric')

            Lt_sqrt = torch.sqrt(self.Lt_history + 1e-10) + 0.0001
            Lt_sqrt[0] = Lt_sqrt[1]  # Overwrite decoder term with L1.
            pt_all = Lt_sqrt / Lt_sqrt.sum()

            time_step = torch.multinomial(pt_all, num_samples=num_graphs, replacement=True)
            pt = pt_all.gather(dim=0, index=time_step)
            return time_step, pt

        elif method == 'symmetric':
            time_step = torch.randint(
                0, self.num_timesteps, size=(num_graphs // 2 + 1,), device=device)
            time_step = torch.cat(
                [time_step, self.num_timesteps - time_step - 1], dim=0)[:num_graphs]
            pt = torch.ones_like(time_step).float() / self.num_timesteps
            return time_step, pt

        else:
            raise ValueError

    def compute_pos_Lt(self, pos_model_mean, x0, xt, t, batch):
        # fixed pos variance
        pos_log_variance = extract(self.posterior_logvar, t, batch)
        pos_true_mean = self.q_pos_posterior(x0=x0, xt=xt, t=t, batch=batch)
        kl_pos = normal_kl(pos_true_mean, pos_log_variance, pos_model_mean, pos_log_variance)
        kl_pos = kl_pos / np.log(2.)

        decoder_nll_pos = -log_normal(x0, means=pos_model_mean, log_scales=0.5 * pos_log_variance)
        assert kl_pos.shape == decoder_nll_pos.shape
        mask = (t == 0).float()[batch]
        loss_pos = scatter_mean(mask * decoder_nll_pos + (1. - mask) * kl_pos, batch, dim=0)
        return loss_pos

    def compute_v_Lt(self, log_v_model_prob, log_v0, log_v_true_prob, t, batch):
        kl_v = categorical_kl(log_v_true_prob, log_v_model_prob)  # [num_atoms, ]
        decoder_nll_v = -log_categorical(log_v0, log_v_model_prob)  # L0
        assert kl_v.shape == decoder_nll_v.shape
        mask = (t == 0).float()[batch]
        loss_v = scatter_mean(mask * decoder_nll_v + (1. - mask) * kl_v, batch, dim=0)
        return loss_v

    def get_diffusion_loss(
            self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, time_step=None
    ):
        num_graphs = batch_protein.max().item() + 1
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode=self.center_pos_mode)

        # 1. sample noise levels
        if time_step is None:
            time_step, pt = self.sample_time(num_graphs, protein_pos.device, self.sample_time_method)
        else:
            pt = torch.ones_like(time_step).float() / self.num_timesteps
        a = self.alphas_cumprod.index_select(0, time_step)  # (num_graphs, )

        # 2. perturb pos and v
        a_pos = a[batch_ligand].unsqueeze(-1)  # (num_ligand_atoms, 1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise  # pos_noise * std
        # Vt = a * V0 + (1-a) / K
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        # 3. forward-pass NN, feed perturbed pos and v, output noise
        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step
        )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']
        pred_pos_noise = pred_ligand_pos - ligand_pos_perturbed
        # atom position
        if self.model_mean_type == 'noise':
            pos0_from_e = self._predict_x0_from_eps(
                xt=ligand_pos_perturbed, eps=pred_pos_noise, t=time_step, batch=batch_ligand)
            pos_model_mean = self.q_pos_posterior(
                x0=pos0_from_e, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        elif self.model_mean_type == 'C0':
            pos_model_mean = self.q_pos_posterior(
                x0=pred_ligand_pos, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        else:
            raise ValueError

        # atom pos loss
        if self.model_mean_type == 'C0':
            target, pred = ligand_pos, pred_ligand_pos
        elif self.model_mean_type == 'noise':
            target, pred = pos_noise, pred_pos_noise
        else:
            raise ValueError
        loss_pos = scatter_mean(((pred - target) ** 2).sum(-1), batch_ligand, dim=0)
        loss_pos = torch.mean(loss_pos)

        # atom type loss
        log_ligand_v_recon = F.log_softmax(pred_ligand_v, dim=-1)
        log_v_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_vt, time_step, batch_ligand)
        log_v_true_prob = self.q_v_posterior(log_ligand_v0, log_ligand_vt, time_step, batch_ligand)
        kl_v = self.compute_v_Lt(log_v_model_prob=log_v_model_prob, log_v0=log_ligand_v0,
                                 log_v_true_prob=log_v_true_prob, t=time_step, batch=batch_ligand)
        loss_v = torch.mean(kl_v)
        loss = loss_pos + loss_v * self.loss_v_weight

        return {
            'loss_pos': loss_pos,
            'loss_v': loss_v,
            'loss': loss,
            'x0': ligand_pos,
            'pred_ligand_pos': pred_ligand_pos,
            'pred_ligand_v': pred_ligand_v,
            'pred_pos_noise': pred_pos_noise,
            'ligand_v_recon': F.softmax(pred_ligand_v, dim=-1)
        }

    @torch.no_grad()
    def likelihood_estimation(
            self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, time_step
    ):
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein')
        assert (time_step == self.num_timesteps).all() or (time_step < self.num_timesteps).all()
        if (time_step == self.num_timesteps).all():
            kl_pos_prior = self.kl_pos_prior(ligand_pos, batch_ligand)
            log_ligand_v0 = index_to_log_onehot(batch_ligand, self.num_classes)
            kl_v_prior = self.kl_v_prior(log_ligand_v0, batch_ligand)
            return kl_pos_prior, kl_v_prior

        # perturb pos and v
        a = self.alphas_cumprod.index_select(0, time_step)  # (num_graphs, )
        a_pos = a[batch_ligand].unsqueeze(-1)  # (num_ligand_atoms, 1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise  # pos_noise * std
        # Vt = a * V0 + (1-a) / K
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step
        )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']
        if self.model_mean_type == 'C0':
            pos_model_mean = self.q_pos_posterior(
                x0=pred_ligand_pos, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        else:
            raise ValueError

        # atom type
        log_ligand_v_recon = F.log_softmax(pred_ligand_v, dim=-1)
        log_v_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_vt, time_step, batch_ligand)
        log_v_true_prob = self.q_v_posterior(log_ligand_v0, log_ligand_vt, time_step, batch_ligand)

        # t = [T-1, ... , 0]
        kl_pos = self.compute_pos_Lt(pos_model_mean=pos_model_mean, x0=ligand_pos,
                                     xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        kl_v = self.compute_v_Lt(log_v_model_prob=log_v_model_prob, log_v0=log_ligand_v0,
                                 log_v_true_prob=log_v_true_prob, t=time_step, batch=batch_ligand)
        return kl_pos, kl_v

    @torch.no_grad()
    def fetch_embedding(self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand):
        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos,
            init_ligand_v=ligand_v,
            batch_ligand=batch_ligand,
            fix_x=True
        )
        return preds

    @torch.no_grad()
    def sample_diffusion(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=None, center_pos_mode=None, pos_only=False):

        # assert protein_pos.device == torch.device('cuda:0'), "protein_pos is not on the correct device"
        # assert init_ligand_pos.device == torch.device('cuda:0'), "init_ligand_pos is not on the correct device"

        if num_steps is None:
            num_steps = self.num_timesteps
        num_graphs = batch_protein.max().item() + 1

        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        
        offset = offset.to(protein_pos.device)

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []
        ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        # time sequence
        time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
            t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=protein_pos.device)
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,

                init_ligand_pos=ligand_pos,
                init_ligand_v=ligand_v,
                batch_ligand=batch_ligand,
                time_step=t
            )
            # for key in ['pred_ligand_pos', 'pred_ligand_v']:
            #     assert preds[key].device == protein_pos.device, f"{key} is not on the correct device"
            # Compute posterior mean and variance
            if self.model_mean_type == 'noise':
                pred_pos_noise = preds['pred_ligand_pos'] - ligand_pos
                pos0_from_e = self._predict_x0_from_eps(xt=ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand) # predicts initial state x0 [jumps in 1 step to predict original training dataset sample] from noise eps, considering the current state xt, noise pred_pos_noise, time, and batch info
                # assert pos0_from_e.device == protein_pos.device, "pos0_from_e is not on the correct device"
                v0_from_e = preds['pred_ligand_v']
            elif self.model_mean_type == 'C0':
                pos0_from_e = preds['pred_ligand_pos']
                v0_from_e = preds['pred_ligand_v']
            else:
                raise ValueError

            pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=ligand_pos, t=t, batch=batch_ligand) # this injects noise sigma term back into backward diffusion process (noise schedule). Since we predicted initial state x0 in 1 step above, we inject some noise (noise from t=0 to t=999 given gaussian is at t=1000) to recover some of the noise. This lets sampling learn over time not make 1 big jump.
            pos_log_variance = extract(self.posterior_logvar, t, batch_ligand) # operates on alpha term. alpha term is coefficient of neural network predicting the noise from gaussian. alpha is related to sigma by alpha^2 + sigma^2 = 1. Reference line 4 from Sampling algorithm on pg. 4 of DDPM paper. epsilon theta is neural network to predict noise. sigma is noise injection scheduling term.
            # no noise when t == 0
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            ligand_pos_next = pos_model_mean.to(protein_pos.device) + nonzero_mask.to(protein_pos.device) * (0.5 * pos_log_variance).exp() * torch.randn_like(ligand_pos) # nonzero_mask to avoid adding noise when t == 0 (start of the generation process)
            ligand_pos = ligand_pos_next

            if not pos_only:
                print("got to not pos_only")
                log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
                log_ligand_v = index_to_log_onehot(ligand_v, self.num_classes)
                log_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
                ligand_v_next = log_sample_categorical(log_model_prob)

                v0_pred_traj.append(log_ligand_v_recon.cpu())
                vt_pred_traj.append(log_model_prob.cpu())
                ligand_v = ligand_v_next

            # ori_ligand_pos = ligand_pos + offset[batch_ligand]
            ori_ligand_pos = ligand_pos

            pos_traj.append(ori_ligand_pos.cpu())
            v_traj.append(ligand_v.cpu())
        
        # ligand_pos = ligand_pos + offset[batch_ligand]
        ligand_pos = ligand_pos
        return {
            'pos': ligand_pos,
            'v': ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'v0_traj': v0_pred_traj,
            'vt_traj': vt_pred_traj
        }
    
    def sample_diffusion_with_energy(self, protein_pos, protein_v, batch_protein,
                        init_ligand_pos, init_ligand_v, batch_ligand, guidance_weight, energy_predictor, tradeoff_coeff, clash_loss_coeff,
                        num_steps=None, center_pos_mode=None, pos_only=False, activate_energy_time=1000):

        gradient_list = []
        gradient_list_after_activation = []
        #############
        init_ligand_pos = torch.tensor(init_ligand_pos, device=protein_pos.device)
        # init_ligand_pos.requires_grad_(True) # Enable gradient computation for x_t
        print(f"guidance_weight: {guidance_weight}")
        #############

        if num_steps is None:
            num_steps = self.num_timesteps
        num_graphs = batch_protein.max().item() + 1
#####################
        print("before ...")
        print(f"protein_pos.requires_grad: {protein_pos.requires_grad}")
        print(f"protein_v.requires_grad: {protein_v.requires_grad}")
        print(f"batch_protein.requires_grad: {batch_protein.requires_grad}")
        print(f"init_ligand_pos.requires_grad: {init_ligand_pos.requires_grad}")
        print(f"init_ligand_v.requires_grad: {init_ligand_v.requires_grad}")
        print(f"batch_ligand.requires_grad: {batch_ligand.requires_grad}")
        # protein_pos, init_ligand_pos, offset = center_pos(
        #     protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)
        # offset = 0.
        print("middle ...")
        print(f"protein_pos.requires_grad: {protein_pos.requires_grad}")
        print(f"protein_v.requires_grad: {protein_v.requires_grad}")
        print(f"batch_protein.requires_grad: {batch_protein.requires_grad}")
        print(f"init_ligand_pos.requires_grad: {init_ligand_pos.requires_grad}")
        print(f"init_ligand_v.requires_grad: {init_ligand_v.requires_grad}")
        print(f"batch_ligand.requires_grad: {batch_ligand.requires_grad}")

        # Initialize lists to store distances
        distances = []

        # Assume `energy` and `previous_distance` are defined
        # previous_distance = float('inf')  # Start with a large initial value for comparison
        previous_distance_vector = None

        clash_losses = []
        energies = []

        # Initialize lists to store trajectory data
        protein_positions = []
        ligand_positions = []

        protein_centers = []
        ligand_centers = []
#####################

        pos_traj, v_traj = [], []
        v0_pred_traj, vt_pred_traj = [], []

        gradient_times = []
        gradient_after_activation_times = []

        guidance_weights = []

        # ligand_pos, ligand_v = init_ligand_pos, init_ligand_v
        # time sequence
        # time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        # for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
        time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        # time_seq = time_seq[:3]
        for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
            print(f"iteration: {i}")
            print(f"number of iterations in time_seq: {len(time_seq)}")
            t = torch.full(size=(num_graphs,), fill_value=i, dtype=torch.long, device=protein_pos.device)
            print(f"enable critic: {torch.is_grad_enabled()}")

            print(f"printing gpu memory {i} ... ")
            update_gpu_memory()
#########################
            # guidance_weight = cosine_beta_scheduler(
            #     timestep=i, 
            #     total_timesteps=len(time_seq),
            #     initial_weight=guidance_weight,
            #     final_weight=0.0
            # )
            guidance_weights.append(guidance_weight)
            print(f"Updated cosine beta guidance_weight at timestep {i}: {guidance_weight}")
#########################
            init_ligand_pos.requires_grad_(True) # Enable gradient computation for x_t

            # print("after ...")
            # print(f"protein_pos.requires_grad: {protein_pos.requires_grad}")
            # print(f"protein_v.requires_grad: {protein_v.requires_grad}")
            # print(f"batch_protein.requires_grad: {batch_protein.requires_grad}")
            # print(f"init_ligand_pos.requires_grad: {init_ligand_pos.requires_grad}")
            # print(f"init_ligand_v.requires_grad: {init_ligand_v.requires_grad}")
            # print(f"batch_ligand.requires_grad: {batch_ligand.requires_grad}")

            mode = "forcefields"
            if(mode == "vanDerWaals"):
                preds = self(
                    protein_pos=protein_pos,
                    protein_v=protein_v,
                    batch_protein=batch_protein,

                    init_ligand_pos=init_ligand_pos,
                    init_ligand_v=init_ligand_v,
                    batch_ligand=batch_ligand,
                    time_step=t
                )
            elif(mode == "forcefields"):
                with torch.no_grad():
                    preds = self(
                        protein_pos=protein_pos,
                        protein_v=protein_v,
                        batch_protein=batch_protein,

                        init_ligand_pos=init_ligand_pos,
                        init_ligand_v=init_ligand_v,
                        batch_ligand=batch_ligand,
                        time_step=t
                    )
            
            # for key, tensor in preds.items():
            #     requires_grad_status = tensor.requires_grad
            #     print(f"tensor in eps_pred[{key}]: {tensor}")
            #     print(f"  Requires gradients: {requires_grad_status}")

            # Compute posterior mean and variance
            if self.model_mean_type == 'noise':
                pred_pos_noise = preds['pred_ligand_pos'] - init_ligand_pos
                print(f"pred_pos_noise requires grad: {pred_pos_noise.requires_grad}")
                pos0_from_e = self._predict_x0_from_eps(xt=init_ligand_pos, eps=pred_pos_noise, t=t, batch=batch_ligand)
                v0_from_e = preds['pred_ligand_v']
            elif self.model_mean_type == 'C0':
                print("got to C0")
                pos0_from_e = preds['pred_ligand_pos']
                v0_from_e = preds['pred_ligand_v']
            else:
                raise ValueError
            
            #################
            for pred in preds:
                preds[pred] = preds[pred].detach()
            del preds
            torch.cuda.empty_cache()
            #################
            print(f"enable pos0_from_e: {torch.is_grad_enabled()}")

            # pos0_from_e.sum().backward()
            # print(f"sample init_ligand_pos.grad: {init_ligand_pos.grad}")
            pos_model_mean = self.q_pos_posterior(x0=pos0_from_e, xt=init_ligand_pos, t=t, batch=batch_ligand)
            pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
            # no noise when t == 0
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            ligand_pos_next = pos_model_mean + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(
                init_ligand_pos.detach())
            print(f"enable q_pos_posterior: {torch.is_grad_enabled()}")
##############################################
            # init_ligand_pos.requires_grad_(True) # Enable gradient computation for x_t
            # init_ligand_pos = init_ligand_pos.detach().requires_grad_(True)

            print("after ...")
            print(f"protein_pos.requires_grad: {protein_pos.requires_grad}")
            print(f"protein_v.requires_grad: {protein_v.requires_grad}")
            print(f"batch_protein.requires_grad: {batch_protein.requires_grad}")
            print(f"init_ligand_pos.requires_grad: {init_ligand_pos.requires_grad}")
            print(f"init_ligand_v.requires_grad: {init_ligand_v.requires_grad}")
            print(f"batch_ligand.requires_grad: {batch_ligand.requires_grad}")

            ########################
            print(f"pos0_from_e: {pos0_from_e}")
            print(f"v0_from_e: {v0_from_e}")
            v0_from_e_int = torch.round(v0_from_e).to(torch.int) # round predicted atom types which are floats to integers
            print(f"v0_from_e_int: {v0_from_e_int}") # why does this give negative atomic numbers??
            print(f"init_ligand_v: {init_ligand_v}")
            
#################################
            if(mode == "vanDerWaals"):
                # energy_pred, energies, previous_distance_vector, distances, protein_positions, ligand_positions, protein_centers, ligand_centers = energy_predictor.vanDerWaals(pos0_from_e.to(protein_pos.device), v0_from_e_int, previous_distance_vector, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers, tradeoff_coeff, clash_loss_coeff) # x_0_pred is the initial predicted ligand position without injected noise 
                energy_pred, energies, previous_distance_vector, distances, protein_positions, ligand_positions, protein_centers, ligand_centers = energy_predictor.vanDerWaals(pos0_from_e.to(protein_pos.device), init_ligand_v, previous_distance_vector, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers, tradeoff_coeff, clash_loss_coeff) # x_0_pred is the initial predicted ligand position without injected noise 
                # energy_pred, energies, previous_distance_vector, distances, protein_positions, ligand_positions, protein_centers, ligand_centers = energy_predictor.vanDerWaals(init_ligand_pos, init_ligand_v, previous_distance_vector, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers, tradeoff_coeff, clash_loss_coeff) # x_0_pred is the initial predicted ligand position without injected noise 
                print(f"enable energy_predictor: {torch.is_grad_enabled()}")
                # print(f"pos0_from_e: {pos0_from_e}")
                print(f"pos0_from_e.requires_grad: {pos0_from_e.requires_grad}")
                print(f"energy_pred.requires_grad: {energy_pred.requires_grad}")

                print("energy_pred is: " + str(energy_pred))

                # Print type of energy_pred
                print(f"Type of energy_pred: {type(energy_pred)}")
                
                # Print the shapes
                print("Shape of energy_pred before backward():", energy_pred.shape)
                # for key, tensor in x_t.items():
                #     print(f"Shape of x_t[{key}]:", tensor.shape)
    ############################
                # # Retain gradients for intermediate tensors if needed
                # init_ligand_pos.retain_grad()
                # energy_pred.retain_grad()

                # grad = torch.autograd.grad(outputs=energy_pred, inputs=init_ligand_pos, retain_graph=True)[0]
                # print(f"grad only: {grad}")
                # energy_pred.backward()

                # energy_pred.backward(retain_graph=True) # add retain_graph=True in an attempt to avoid RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed) but runs into memory issues 
                energy_pred.backward()
    ############################
                print(f"enable energy_pred.backward: {torch.is_grad_enabled()}")
                print("Shape of energy_pred after backward():", (energy_pred.shape))
                # Print the gradients of energy_pred (if needed)
                if energy_pred.grad is not None:
                    print(f"\nenergy_pred.grad: {energy_pred.grad}")
                else:
                    print(f"energy_pred.grad is None")

                # print(f"init_ligand_pos grad: {init_ligand_pos.grad}")

                x_t = {
                    'protein_pos': protein_pos,
                    'protein_v': protein_v,
                    'batch_protein': batch_protein,
                    'init_ligand_pos': init_ligand_pos,
                    'init_ligand_v': init_ligand_v,
                    'batch_ligand': batch_ligand
                }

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

                print(f"enable LIGAND_POS: {torch.is_grad_enabled()}")
                # init_ligand_pos = ligand_pos_next - guidance_weight * energy_grads['init_ligand_pos'] # ligand pos at next time step is predicted position due to targetdiff + noise due to energy gradients 
                # init_ligand_pos = ligand_pos_next - guidance_weight * init_ligand_pos.grad
    ##########################
                if init_ligand_pos.grad is not None:
                    gradient_times.append(i)
                    gradient_list.append(init_ligand_pos.grad)

                # if init_ligand_pos.grad is not None and i < activate_energy_time:
                # if init_ligand_pos.grad is not None:
                #     print(f"activate_energy_time: {activate_energy_time}")
                #     gradient_after_activation_times.append(i)
                #     gradient_list_after_activation.append(init_ligand_pos.grad)
                #     # Compute the new position without performing in-place operations
                #     print(f"init_ligand_pos.grad before reset: {init_ligand_pos.grad}") # This should now be safe
                #     updated_ligand_pos = ligand_pos_next - guidance_weight * init_ligand_pos.grad.detach()
                #     # Optionally, you might want to ensure the tensor is of the same shape or requires other adjustments
                #     # init_ligand_pos = updated_ligand_pos.clone().detach().requires_grad_(True)
                #     print("zeroing grad...")
                #     init_ligand_pos.grad = None
                #     init_ligand_pos = updated_ligand_pos

                #     # energy_pred.zero_grad()
                #     print(f"at time: {i}") 
                #     print(f"guidance weight: {guidance_weight}")
                #     # print(f"subtract {guidance_weight * init_ligand_pos.grad}")
                #     print(f"init_ligand_pos.grad after reset: {init_ligand_pos.grad}") # This should now be safe

                #     init_ligand_pos = init_ligand_pos.detach() ### --> this completely detaches it from the computation graph and gradient is set to true again on the next iteration
                # else:
                    # Handle the case where init_ligand_pos.grad is None
                    # For example, you might want to skip the update or set a default behavior
                print(f"Warning: init_ligand_pos.grad is None, skipping update in step {i}.")
                    # Optionally, you can set init_ligand_pos to ligand_pos_next if no gradient is available
                init_ligand_pos = ligand_pos_next.detach()

            elif(mode == "forcefields"):
                # print("running force fields")
                # energy_batch, grad_batch = energy_predictor.calcFF(pos0_from_e.to(protein_pos.device), init_ligand_v)
                # # Generate grad_batch with the same shape as init_ligand_pos
                # grad_batch = torch.randn(*init_ligand_pos.shape) * 1000
                # print("calculated FF")
                # grad_batch = grad_batch.to(ligand_pos_next.device)
                # print(f"init_ligand_pos before: {init_ligand_pos}")
                # updated_ligand_pos = ligand_pos_next -  grad_batch.detach() / (1.0 + torch.linalg.norm(grad_batch.detach(), axis=-1, keepdims=True))
                # # Remove the batch dimension
                # updated_ligand_pos = updated_ligand_pos.squeeze(0)
                # init_ligand_pos.grad = None
                # init_ligand_pos = updated_ligand_pos 
                # init_ligand_pos = init_ligand_pos.detach()
                # print(f"init_ligand_pos after: {init_ligand_pos}")
                # print("done with first iteration")
                # # del energy_batch, grad_batch
                # torch.cuda.empty_cache()
                # energy_pred, energies, previous_distance_vector, distances, protein_positions, ligand_positions, protein_centers, ligand_centers = energy_predictor.vanDerWaals(pos0_from_e.to(protein_pos.device), init_ligand_v, previous_distance_vector, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers, tradeoff_coeff, clash_loss_coeff) # x_0_pred is the initial predicted ligand position without injected noise 
                # energy_pred.backward()
                energy_batch, grad_batch = energy_predictor.calcFF(pos0_from_e, init_ligand_v)
                print(f"energy_batch: {energy_batch}")
                print(f"grad_batch: {grad_batch}")
                print(f"init_ligand_pos before: {init_ligand_pos}")
                ligand_pos_next = ligand_pos_next.to(protein_pos.device)
                grad_batch = grad_batch.to(protein_pos.device)
                updated_ligand_pos = ligand_pos_next - grad_batch / (1.0 + torch.linalg.norm(grad_batch, axis=-1, keepdims=True))
                print(f"updated_ligand_pos.shape before: {updated_ligand_pos.shape}")
                print(f"init_ligand_pos.shape: {init_ligand_pos.shape}")
                updated_ligand_pos = updated_ligand_pos.squeeze(0)
                print(f"updated_ligand_pos.shape after: {updated_ligand_pos.shape}")
                # updated_ligand_pos = ligand_pos_next -  grad_batch.detach() / (1.0 + torch.linalg.norm(grad_batch.detach(), axis=-1, keepdims=True))
                init_ligand_pos = updated_ligand_pos 
                print(f"init_ligand_pos after: {init_ligand_pos}")
                # energy_batch.backward()
                # init_ligand_pos.backward()
                # init_ligand_pos = init_ligand_pos.detach()
                # del init_ligand_pos
                torch.cuda.empty_cache()
                # grad_batch[0][0][0].backward()
                # energy_batch = energy_batch.detach()
                # init_ligand_pos = ligand_pos_next.detach()

            #############################
            if not pos_only:
                print("got to not pos_only")
                log_ligand_v_recon = F.log_softmax(v0_from_e, dim=-1)
                log_ligand_v = index_to_log_onehot(init_ligand_v, self.num_classes)
                log_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_v, t, batch_ligand)
                ligand_v_next = log_sample_categorical(log_model_prob)

                v0_pred_traj.append(log_ligand_v_recon.cpu())
                vt_pred_traj.append(log_model_prob.cpu())
                init_ligand_v = ligand_v_next
            #############################

            # Save trajectories to JSON file
            trajectory_data = {
                'protein_centers': protein_centers,
                'ligand_centers': ligand_centers
            }
            
            # print("Protein Centers:")
            # for i, pos in enumerate(trajectory_data['protein_centers']):
            #     if i % 50 == 0:
            #         print(f"Step {i}: {pos}")

            # print("\nLigand Centers:")
            # for i, pos in enumerate(trajectory_data['ligand_centers']):
            #     if i % 50 == 0:
            #         print(f"Step {i}: {pos}")

            with open('trajectories.json', 'w') as f:
                json.dump(trajectory_data, f)

            print("dump")
            # print(json.dumps(trajectory_data, indent=2))  # Use json.dumps to format the output nicely
#########################            
            ori_ligand_pos = init_ligand_pos 
            # ori_ligand_pos = init_ligand_pos + offset[batch_ligand]
            # pos_traj.append(ori_ligand_pos.cpu())
            pos_traj.append(ori_ligand_pos.detach().cpu())
            # v_traj.append(init_ligand_v.cpu())
            v_traj.append(init_ligand_v.detach().cpu())

###################
            # energy_grads = energy_grads.detach()
            # del ori_ligand_pos, ligand_v_next, log_ligand_v_recon, log_ligand_v, updated_ligand_pos, energy_grads
            torch.cuda.empty_cache()
            import gc
            gc.collect()

            t = t.detach()
            del t
            torch.cuda.empty_cache()
###################            
            
            # assert(False)

        plot_gpu_memory(timestamps, total_memory, reserved_memory, allocated_memory, free_memory)
        plot_gradients_over_time(gradient_times, gradient_list, gradient_after_activation_times, gradient_list_after_activation)
        plot_energies_and_distances(clash_losses, distances, energies, clash_loss_scale=1000)
        plot_guidance_weight(timestamps, guidance_weights)
        # init_ligand_pos = init_ligand_pos + offset[batch_ligand]
        init_ligand_pos = init_ligand_pos

        plot_3d_trajectory(protein_positions, ligand_positions, ligand_centers)

        return {
            'pos': init_ligand_pos,
            'v': init_ligand_v,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
            'v0_traj': v0_pred_traj,
            'vt_traj': vt_pred_traj
        }

def cosine_beta_scheduler(timestep, total_timesteps, initial_weight, final_weight):
    """
    Cosine beta scheduler to adjust the guidance weight.
    
    Args:
        timestep (int): The current timestep.
        total_timesteps (int): The total number of timesteps.
        initial_weight (float): The initial guidance weight.
        final_weight (float): The final guidance weight.
        
    Returns:
        float: The adjusted guidance weight.
    """
    if initial_weight is None or final_weight is None:
        raise ValueError("initial_weight and final_weight must not be None")
    cos_inner = (math.pi * timestep) / (2 * total_timesteps)
    beta = final_weight + (initial_weight - final_weight) * math.cos(cos_inner)
    return beta

### for train_critic.py ###
# def extract(coef, t, batch):
#     # out = coef[t][batch]
#     if coef.dim() == 2:
#         out = coef[t][batch]
#     elif coef.dim() == 1:
#         out = coef[t]
#     return out.unsqueeze(-1)

def plot_guidance_weight(timesteps, guidance_weights):
    """
    Plots the guidance weight over time and saves the plot as a PNG file.
    
    Args:
        timesteps (list): List of timesteps.
        guidance_weights (list): List of corresponding guidance weights.
        filename (str): Name of the file to save the plot.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(timesteps, guidance_weights, label='Guidance Weight', color='blue')
    plt.xlabel('Timestep')
    plt.ylabel('Guidance Weight')
    plt.title('Guidance Weight Over Time')
    plt.legend()
    plt.grid(True)
    
    # Save plot as PNG file
    plt.savefig('guidance_weight_plot.png', format="png", dpi=300)
    print(f"Plot saved as {'guidance_weight_plot.png'}")

def plot_energies_and_distances(clash_losses, distances, energies, clash_loss_scale=1000):
    # Compute L2 norms of the distance vectors
    distance_magnitudes = [torch.norm(torch.tensor(dist)).item() for dist in distances]

    for time, distance_magnitude in enumerate(distance_magnitudes):
        if time % 20 == 0:
            print(f"distance_magnitude at iteration {time} is: {distance_magnitude}" )

    # Scale clash losses
    scaled_clash_losses = [clash_loss * clash_loss_scale for clash_loss in clash_losses]
    for time, scaled_clash_loss in enumerate(scaled_clash_losses):
        if time % 20 == 0:
            print(f"scaled_clash_loss at iteration {time} is: {scaled_clash_loss}")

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
    plt.savefig("final_distances_clash_losses_energies.png", format="png", dpi=300)

    # Close the plot
    plt.close()


### for sample_diffusion.py ###
def extract(coef, t, batch):
    out = coef[t][batch]
    return out.unsqueeze(-1)

def compute_radius(positions):
    # Compute the center of mass
    center_of_mass = positions.mean(dim=0)
    
    # Compute the distances of each atom from the center of mass
    distances = torch.norm(positions - center_of_mass, dim=1)
    
    # The radius is the maximum distance from the center of mass
    radius = distances.max().item()
    return radius

def plot_sphere(center, radius, num_points=5):
    """
    Create a sphere in 3D space.


    :param center: The center of the sphere (x, y, z).
    :param radius: The radius of the sphere.
    :param num_points: The number of points to sample on the sphere.
    :return: x, y, z coordinates of the sphere's surface.
    """
    u = np.linspace(0, 2 * np.pi, num_points)
    v = np.linspace(0, np.pi, num_points)
    u, v = np.meshgrid(u, v)

    # print(f"center: {center}")
    # print(f"Shape of center: {np.array(center).shape}")
    # print(f"radius: {radius}")
    # print(f"Shape of radius: {np.array(radius).shape}")
    
    x = radius * np.sin(v) * np.cos(u) + center[0]
    y = radius * np.sin(v) * np.sin(u) + center[1]
    z = radius * np.cos(v) + center[2]
    
    return x, y, z

# def plot_sphere(center, radius, num_points=5):
#     """
#     Create a sphere in 3D space.

#     :param center: The center of the sphere (x, y, z). Should be a list or array with 3 elements.
#     :param radius: The radius of the sphere. Should be a scalar value.
#     :param num_points: The number of points to sample on the sphere.
#     :return: x, y, z coordinates of the sphere's surface.
#     """
    
#     # print(f"center: {center}")
#     # print(f"Shape of center: {np.array(center).shape}")
#     # print(f"radius: {radius}")
#     # print(f"Shape of radius: {np.array(radius).shape}")

#     # Ensure center is a NumPy array with the correct shape
#     center = np.asarray(center)
#     if center.shape != (3,):
#         raise ValueError("Center should be a 1D array or list with 3 elements.")

#     # Ensure radius is a scalar
#     if np.issubdtype(type(radius), np.number):
#         radius = float(radius)
#     else:
#         raise ValueError("Radius should be a numerical value.")

#     # Create the spherical coordinate system
#     u = np.linspace(0, 2 * np.pi, num_points)
#     v = np.linspace(0, np.pi, num_points)
#     u, v = np.meshgrid(u, v)

#     # Calculate the sphere coordinates
#     x = radius * np.sin(v) * np.cos(u) + center[0]
#     y = radius * np.sin(v) * np.sin(u) + center[1]
#     z = radius * np.cos(v) + center[2]
    
#     return x, y, z

def plot_3d_trajectory(protein_positions, ligand_positions, ligand_centers):
    # Convert positions to lists of coordinates and radii
    # print(f"protein_positions: {protein_positions}")
    # protein_coords_traj = [pos[0] for pos in protein_positions]
    # protein_coords = protein_positions[0]

    # print(f"ligand_positions: {ligand_positions}")
    ligand_positions_cpu = [pos.cpu().detach().numpy() if torch.is_tensor(pos) else np.array(pos) for pos in ligand_positions]
    # print(f"Shape of ligand_positions: {np.array(ligand_positions_cpu).shape}")
    # ligand_coords = [pos[0] for pos in ligand_positions]

    # ligand_coords = [ligand_positions[0]]

    # Convert tensors to NumPy arrays and move to CPU if necessary
    def to_numpy_array(coords):
        return [pos.detach().cpu().numpy() if isinstance(pos, torch.Tensor) else np.array(pos) for pos in coords]

    # protein_coords = to_numpy_array(protein_coords)
    # ligand_coords = to_numpy_array(ligand_coords)

    # protein_coords_traj = to_numpy_array(protein_coords_traj)
    
    # Prepare protein and ligand coordinates
    protein_coords_traj = to_numpy_array([pos[0] for pos in protein_positions])    
    protein_coords = to_numpy_array([protein_positions[0]])
    # print(f"protein_coords: {protein_coords}")
    ligand_coords = to_numpy_array([ligand_positions[0]])
    # print(f"ligand_coords: {ligand_coords}")
    ligand_coords_cpu = [coords.cpu().detach().numpy() if torch.is_tensor(coords) else np.array(coords) for coords in ligand_coords]
    # print(f"Shape of ligand_coords: {np.array(ligand_coords_cpu).shape}")

    # Create a 3D plot using Plotly
    fig = go.Figure()
    
    num_points = len(protein_coords_traj)
    zeros_array = np.zeros(num_points)

    print(f"protein_coords[0]: {protein_coords[0]}")
    print(f"protein_coords[0][0]: {protein_coords[0][0]}")
    # Add protein trajectory
    # fig.add_trace(go.Scatter3d(
    #     x=zeros_array,
    #     y=zeros_array,
    #     z=zeros_array,
    #     mode='lines+markers',
    #     name='Protein Trajectory',
    #     line=dict(color='blue', width=4),
    #     marker=dict(size=5, color='blue')
    # ))

    # Add ligand trajectory
    # fig.add_trace(go.Scatter3d(
    #     x=[pos[0] for pos in ligand_coords],
    #     y=[pos[1] for pos in ligand_coords],
    #     z=[pos[2] for pos in ligand_coords],
    #     mode='lines+markers',
    #     name='Ligand Trajectory',
    #     line=dict(color='red', width=4),
    #     marker=dict(size=5, color='red')
    # ))

    protein_radii = [0.1] * len(protein_coords)  # Replace with actual radii if available
    ligand_radii = [0.05] * len(ligand_coords)    # Replace with actual radii if available


    # Plot spheres representing protein atoms
    # for center_protein, radius_protein in zip(protein_coords, protein_radii):
    # for protein_atom in protein_coords:
    for coord_set in protein_coords:
        for protein_atom in coord_set:
            # x_protein, y_protein, z_protein = plot_sphere(center_protein, radius_protein)
            # print(f"protein_atom: {protein_atom}, shape: {protein_atom.shape}")
            x_protein, y_protein, z_protein = plot_sphere(protein_atom, 0.1)
            fig.add_trace(go.Mesh3d(
                x=x_protein.flatten(),
                y=y_protein.flatten(),
                z=z_protein.flatten(),
                opacity=0.5,
                color='blue',
                visible=False  # Initially hidden
            ))

    # # Plot spheres representing ligand atoms
    # for center_ligand, radius_ligand in zip(ligand_coords, ligand_radii):
    #     x_ligand, y_ligand, z_ligand = plot_sphere(center_ligand, radius_ligand)
    #     fig.add_trace(go.Mesh3d(
    #         x=x_ligand.flatten(),
    #         y=y_ligand.flatten(),
    #         z=z_ligand.flatten(),
    #         opacity=0.5,
    #         color='red',
    #         visible=False  # Initially hidden
    #     ))
    # print(f"ligand_positions: {ligand_positions}")
    # print(f"ligand_coords: {ligand_coords}")

    # for ligand_coords in ligand_positions:
    #     for ligand_atom in ligand_coords:
    #     # for ligand_atom in time_step:
    #     #     print(f"time_step: {time_step}")
    #     #     print(f"ligand_atom: {ligand_atom}")
    #         print(f"ligand_atom: {ligand_atom}")
    #         ligand_atom = ligand_atom.detach().cpu().numpy()
    #         x_ligand, y_ligand, z_ligand = plot_sphere(ligand_atom, 0.03)
    #         fig.add_trace(go.Mesh3d(
    #             x=x_ligand.flatten(),
    #             y=y_ligand.flatten(),
    #             z=z_ligand.flatten(),
    #             opacity=0.5,
    #             color='red',
    #             visible=False  # Initially hidden
    #         ))

    time_steps = np.arange(len(ligand_positions))
    for time_step, ligand_coords in zip(time_steps, ligand_positions):
        if time_step % 4 != 0: 
            continue
        # print(f"Time step: {time_step}")
        # print(f"Ligand coordinates: {ligand_coords}")
        for ligand_atom in ligand_coords:
        # for ligand_atom in time_step:
        #     print(f"time_step: {time_step}")
        #     print(f"ligand_atom: {ligand_atom}")
            # print(f"ligand_atom: {ligand_atom}")
            ligand_atom = ligand_atom.detach().cpu().numpy()
            x_ligand, y_ligand, z_ligand = plot_sphere(ligand_atom, 0.03)
            fig.add_trace(go.Mesh3d(
                x=x_ligand.flatten(),
                y=y_ligand.flatten(),
                z=z_ligand.flatten(),
                opacity=0.5,
                color='red',
                visible=False,  # Initially hidden
                name=f'time: {time_step}'
            ))

    # print(f"ligand_centers: {ligand_centers}")
    print(f"Number of time steps: {len(time_steps)}")
    print(f"size of ligand_centers: {len(ligand_centers)}")
    # Create frames for animation
    num_frames = min(len(protein_coords), len(ligand_coords))
    frames = [go.Frame(
        data=[
            go.Scatter3d(
                x=zeros_array[:k+1],
                y=zeros_array[:k+1],
                z=zeros_array[:k+1],
                mode='lines+markers',
                line=dict(color='blue', width=4),
                marker=dict(size=5, color='blue'),
                name='Proteins'
            ),
            go.Scatter3d(
                x=[pos[0] for pos in ligand_centers[:k+1]],
                y=[pos[1] for pos in ligand_centers[:k+1]],
                z=[pos[2] for pos in ligand_centers[:k+1]],
                mode='lines+markers',
                line=dict(color='red', width=4),
                marker=dict(size=5, color='red'),
                name=f'Time {time_steps[k]:.2f}'  # Use time step as part of frame name
            )
        ],
        name=f'Time {time_steps[k]:.2f}'  # Use time step as part of frame name
    ) for k in range(num_frames)]

    fig.frames = frames
    print(f"\nNumber of frames created: {len(fig.frames)}")

    # Add animation controls and sphere visibility toggle
    fig.update_layout(
        updatemenus=[
            dict(
                type='buttons',
                showactive=False,
                buttons=[
                    dict(
                        label='Play',
                        method='animate',
                        args=[None, dict(
                            frame=dict(duration=100, redraw=True),
                            fromcurrent=True,
                            transition=dict(duration=0)
                        )]
                    ),
                    dict(
                        label='Pause',
                        method='animate',
                        args=[[None], dict(
                            mode='immediate',
                            frame=dict(duration=0, redraw=True),
                            transition=dict(duration=0)
                        )]
                    ),
                    dict(
                        label='Toggle Protein Spheres',
                        method='update',
                        args=[{'visible': [True] * len(protein_radii) + [True] * len(ligand_radii)},
                              {'showlegend': True}]
                    ),
                    dict(
                        label='Toggle Ligand Spheres',
                        method='update',
                        args=[{'visible': [True] * len(protein_radii) + [True] * len(ligand_radii)},
                              {'showlegend': True}]
                    )
                ]
            ),
            dict(
                type='dropdown',
                x=1.15,
                y=0.7,
                buttons=[
                    dict(
                        label='Show Protein Spheres',
                        method='update',
                        args=[{'visible': [True] * len(protein_radii) + [False] * len(ligand_radii)}]
                    ),
                    dict(
                        label='Hide Protein Spheres',
                        method='update',
                        args=[{'visible': ['legendonly'] * len(protein_radii) + [False] * len(ligand_radii)}]
                    ),
                    dict(
                        label='Show Ligand Spheres',
                        method='update',
                        args=[{'visible': [False] * len(protein_radii) + [True] * len(ligand_radii)}]
                    ),
                    dict(
                        label='Hide Ligand Spheres',
                        method='update',
                        args=[{'visible': [False] * len(protein_radii) + ['legendonly'] * len(ligand_radii)}]
                    ),
                    dict(
                        label='Show All Spheres',
                        method='update',
                        args=[{'visible': [True] * len(protein_radii) + [True] * len(ligand_radii)}]
                    ),
                    dict(
                        label='Hide All Spheres',
                        method='update',
                        args=[{'visible': ['legendonly'] * len(protein_radii) + ['legendonly'] * len(ligand_radii)}]
                    )
                ]
            )
        ],
        title='3D Animation of Protein and Ligand Trajectories',
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z'
        )
    )

    # Save to HTML
    fig.write_html('3d_trajectory_animation.html')

    # Optionally open the HTML file in the default web browser
    html_file = '3d_trajectory_animation.html'
    webbrowser.open('file://' + os.path.realpath(html_file))