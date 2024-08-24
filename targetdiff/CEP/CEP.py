import torch
from models.energy_predictor import energyPredictor

energy_predictor = energyPredictor(config, batch.protein_pos, batch_protein, batch_ligand, energy_drift_opt=config.sample.energy_drift) # take energy drift from config file

def update_q0(self, data):
    s = data["s"]
    a = data["a"]
    r = data["r"]
    s_ = data["s_"]
    d = data["d"]

    fake_a = data['fake_a']
    fake_a_ = data['fake_a_']
    with torch.no_grad():
        softmax = nn.Softmax(dim=1)
        next_energy = self.q0_target(fake_a_ , torch.stack([s_]*fake_a_.shape[1] ,axis=1)).detach().squeeze() # <bz, 16>            
        next_v = torch.sum(softmax(self.args.q_alpha * next_energy) * next_energy, dim=-1, keepdim=True)

    # Update Q function
    targets = r + (1. - d.float()) * self.discount * next_v.detach()
    qs = self.q0.both(a, s)
    q_loss = sum(F.mse_loss(q, targets) for q in qs) / len(qs)
    self.q_optimizer.zero_grad(set_to_none=True)
    q_loss.backward()
    self.q_optimizer.step()
    
    # Update target
    update_target(self.q0, self.q0_target, 0.005)

# wrap this in ScoreModel class
def update_qt(self, data):
    # input  many s <bz, S>  anction <bz, M, A>,
    # change data to protein and ligand pos and h
    s = data['s'] # states
    a = data['a'] # actions
    fake_a = data['fake_a'] # alternative set of actions
    # energy is computed as a combination of fake_a and stacked version of s (guessed actions and states)
    energy = self.q0_target(fake_a , torch.stack([s]*fake_a.shape[1] ,axis=1)).detach().squeeze() # change this to van der waals
#######################
    energy = energy_predictor.vanDerWaals()
#######################

    self.all_mean = torch.mean(energy, dim=-1).detach().cpu().squeeze().numpy()
    self.all_std = torch.std(energy, dim=-1).detach().cpu().squeeze().numpy()
    
    # if self.args.method == "mse":
    #     random_t = torch.rand(a.shape[0], device=s.device) * (1. - 1e-3) + 1e-3
    #     z = torch.randn_like(a)
    #     alpha_t, std = schedule.marginal_prob_std(random_t)
    #     perturbed_a = a * alpha_t[..., None] + z * std[..., None]

    #     # calculate sample based baselines
    #     # sample_based_baseline = torch.max(energy, dim=-1, keepdim=True)[0]  #<bz , 1>
    #     sample_based_baseline = 0.0
    #     self.debug_used = (self.q0_target(a, s).detach() * self.alpha - sample_based_baseline * self.alpha).detach().cpu().squeeze().numpy()
    #     loss = torch.mean((self.qt(perturbed_a, random_t, s) - self.q0_target(a, s).detach() * self.alpha + sample_based_baseline * self.alpha)**2)
    # elif self.args.method == "emse":
    #     random_t = torch.rand(a.shape[0], device=s.device) * (1. - 1e-3) + 1e-3
    #     z = torch.randn_like(a)
    #     alpha_t, std = schedule.marginal_prob_std(random_t)
    #     perturbed_a = a * alpha_t[..., None] + z * std[..., None]

    #     # calculate sample based baselines
    #     # sample_based_baseline = (torch.logsumexp(energy*self.alpha, dim=-1, keepdim=True)- np.log(energy.shape[1])) /self.alpha   #<bz , 1>
    #     sample_based_baseline = torch.max(energy, dim=-1, keepdim=True)[0]  #<bz , 1>
    #     self.debug_used = (self.q0_target(a, s).detach() * self.alpha - sample_based_baseline * self.alpha).detach().cpu().squeeze().numpy()
    #     def unlinear_func(value, alpha, clip=False):
    #         if clip:
    #             return torch.exp(torch.clamp(value*alpha, -100, 4.5))
    #         else:
    #             return torch.exp(value*alpha)
    #     loss = torch.mean((unlinear_func(self.qt(perturbed_a, random_t, s), 1.0, clip=True) - unlinear_func(self.q0_target(a, s).detach() - sample_based_baseline, self.alpha, clip=True))**2)
    if self.args.method == "CEP":
        # CEP guidance method, as proposed in the paper
        logsoftmax = nn.LogSoftmax(dim=1)
        softmax = nn.Softmax(dim=1)
        
        x0_data_energy = energy * self.alpha
        # random_t = torch.rand((fake_a.shape[0], fake_a.shape[1]), device=s.device) * (1. - 1e-3) + 1e-3
        random_t = torch.rand((fake_a.shape[0], ), device=s.device) * (1. - 1e-3) + 1e-3
        random_t = torch.stack([random_t] * fake_a.shape[1], dim=1)
        z = torch.randn_like(fake_a)
        alpha_t, std = schedule.marginal_prob_std(random_t)
        perturbed_fake_a = fake_a * alpha_t[..., None] + z * std[..., None]
        xt_model_energy = self.qt(perturbed_fake_a, random_t, torch.stack([s]*fake_a.shape[1] ,axis=1)).squeeze() # perturbed actions (perturbed_fake_a) are passed through qt model to get xt_model_energy (energy distribution of perturbed actions)
        p_label = softmax(x0_data_energy)
        self.debug_used = torch.flatten(p_label).detach().cpu().numpy()
        # loss compares the energy distribution of the perturbed actions (xt_model_energy) to the softmax of the initial energy (p_label)
        loss = -torch.mean(torch.sum(p_label * logsoftmax(xt_model_energy), axis=-1))  #  <bz,M>
    else:
        raise NotImplementedError

    self.qt_optimizer.zero_grad(set_to_none=True)
    loss.backward() # this step is computing energy guidance by calculating the gradients --> but don't know where it updates ligand position based on these gradients --> possibly in train_diffusion.py once we integrate loss2
    self.qt_optimizer.step()

    return loss.detach().cpu().numpy()