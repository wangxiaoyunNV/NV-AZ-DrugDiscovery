# Similar to critic function from CEP --> used to learn energy function of molecules with little to no clashes

# use Van Der Waals Heuristic to evaluate energy of each molecule here

####################
import torch
from models.molopt_score_model import ScorePosNet3D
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

from utils.data import ProteinLigandData, PDBProtein # for VanDerWaals

def guided_diffusion_step(diffusion_model, energy_predictor, x_t, t, desired_energy, guidance_weight):
    # Unpack or compute necessary arugments for forward pass
    protein_pos, protein_v, batch_protein, init_ligand_pos, init_ligand_v, batch_ligand = x_t
    time_step = t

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

    # Compute the predicted x_0 from the predicted noise
    x_0_pred = diffusion_model._predict_x0_from_eps(x_t, eps_pred, t)

    # Forward pass through the energy predictor to get the predicted energy --> call vanDerWaals() function
    energy_pred = energy_predictor.vanDerWaals(x_0_pred)

    # Calculate the loss between the predicted energy and the desired energy
    energy_loss = energy_pred - desired_energy

    # Calculate the gradients of the energy loss with respect to x_t
    energy_grads = torch.autograd.grad(energy_loss, x_t, retain_graph=True)[0]

    # Apply guidance: update the predicted noise with the energy gradients
    eps_guided = eps_pred - guidance_weight * energy_grads

    # Return the guided noise prediction
    return eps_guided

def diffusion_process_with_energy_guidance(diffusion_model, energy_predictor, initial_noise, timesteps, desired_energy, guidance_weight): # this trains the model and computes gradient
    x_t = initial_noise # x_t is the data at timestep t in the diffusion process
    for t in range(timesteps):
        x_t.requires_grad_(True) # Enable gradient computation for x_t
        eps_guided = guided_diffusion_step(diffusion_model, energy_predictor, x_t, t, desired_energy, guidance_weight)
        x_t = x_t - eps_guided # Update x_t with the guided noise
        x_t = x_t.detach() # Detach x_t to prevent gradient accumulation
    return x_t

# Define necessary arguments
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # for diffusion model
    parser.add_argument('config', type=str, help='Path to the config file')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use for training')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training and validation')
    parser.add_argument('--noise_dim', type=int, default=128, help='Dimensionality of the initial noise')
    parser.add_argument('--timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    parser.add_argument('--guidance_weight', type=float, default=0.1, help='Guidance weight for energy prediction')

    # for energy heuristic
    parser.add_argument('config', type=str)
    parser.add_argument('--ori_data_path', type=str, default='./data/test_set')
    parser.add_argument('--batch_size', type=int, default=100)
    args = parser.parse_args()

    # Load configuration
    config = misc.load_config(args.config)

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

    # Model and energy predictor
    diffusion_model = ScorePosNet3D(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim
    ).to(args.device)

    # process arguments that go into energyPredictor() function call

    full_protein = PDBProtein(os.path.join(args.ori_data_path, data.src_protein_filename))
    full_protein_pos = torch.from_numpy(full_protein.to_dict_atom()['pos'].astype(np.float32))

    ori_x0 = args.ori_data_path

    full_batch_protein = torch.arange(n_data).repeat_interleave(len(full_protein_pos)).to(device)

    batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)

    energy_drift_opt=config.sample.energy_drift

    # call VanDerWaals evaluation with energyPredictor() function
    energy_predictor = energyPredictor(full_protein_pos, ori_x0, full_batch_protein, batch_ligand, energy_drift_opt).to(args.device)

    # Initialize training components
    optimizer = utils_train.get_optimizer(config.train.optimizer, diffusion_model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    # Start with noisy molecules
    initial_noise = torch.randn((args.batch_size, args.noise_dim)).to(args.device)
    desired_energy = torch.tensor([0] * args.batch_size).to(args.device) # this is an arbitrarily low energy --> all desired energies are 0

    # Generate molecules with guided diffusion
    generated_molecules = diffusion_process_with_energy_guidance(
        diffusion_model,
        energy_predictor,
        initial_noise,
        timesteps=args.timesteps,
        desired_energy=desired_energy,
        guidance_weight=args.guidance_weight
    )

    # Example to save generated molecules
    torch.save(generated_molecules, os.path.join(ckpt_dir, 'generated_molecules.pt'))
    writer.close()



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