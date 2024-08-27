import torch
from models.energy_predictor import energyPredictor

energy_predictor = energyPredictor(config, batch.protein_pos, batch_protein, batch_ligand, energy_drift_opt=config.sample.energy_drift) # take energy drift from config file

class Critic_Guide(nn.Module):
    def __init__(self, adim, sdim) -> None:
        super().__init__()
        # is sdim is 0  means unconditional guidance
        self.conditional_sampling = False if sdim==0 else True
        self.q0 = None
        self.qt = None

    def forward(self, a, condition=None):
        return self.q0(a, condition)

    def calculate_guidance(self, a, t, condition=None):
        raise NotImplementedError
    
    def calculateQ(self, a, condition=None):
        return self(a, condition)
    
    def update_q0(self, data):
        raise NotImplementedError
    
    def update_qt(self, data):
        raise NotImplementedError
    
class QGPO_Critic(Critic_Guide):
    def __init__(self, adim, sdim, args) -> None:
        super().__init__(adim, sdim)
        # is sdim is 0  means unconditional guidance
        assert sdim > 0
        # only apply to conditional sampling here
        self.q0 = TwinQ(adim, sdim).to(args.device)
        self.q0_target = copy.deepcopy(self.q0).requires_grad_(False).to(args.device)
        self.qt = GuidanceQt(adim, sdim).to(args.device)
        self.q_optimizer = torch.optim.Adam(self.q0.parameters(), lr=3e-4)
        self.qt_optimizer = torch.optim.Adam(self.qt.parameters(), lr=3e-4)
        self.discount = 0.99
        
        self.args = args
        self.alpha = args.alpha
        self.guidance_scale = 1.0

    # def calculate_guidance(self, a, t, condition=None):
    #     with torch.enable_grad():
    #         a.requires_grad_(True)
    #         Q_t = self.qt(a, t, condition)
    #         guidance =  self.guidance_scale * torch.autograd.grad(torch.sum(Q_t), a)[0]
    #     return guidance.detach()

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
    
####################################################################

class ScoreBase(nn.Module):
    def __init__(self, input_dim, output_dim, marginal_prob_std, embed_dim=32, args=None):
        super().__init__()
        self.output_dim = output_dim
        self.embed = nn.Sequential(GaussianFourierProjection(embed_dim=embed_dim),
            nn.Linear(embed_dim, embed_dim))
        self.device=args.device
        self.noise_schedule = dpm_solver_pytorch.NoiseScheduleVP(schedule='linear')
        self.dpm_solver = dpm_solver_pytorch.DPM_Solver(self.forward_dmp_wrapper_fn, self.noise_schedule, predict_x0=True)
        # self.dpm_solver = dpm_solver_pytorch.DPM_Solver(self.forward_dmp_wrapper_fn, self.noise_schedule)
        self.marginal_prob_std = marginal_prob_std
        self.q = []
        self.q.append(QGPO_Critic(adim=output_dim, sdim=input_dim-output_dim, args=args))
        self.args = args

    def forward_dmp_wrapper_fn(self, x, t):
        score = self(x, t)
        result = - (score + self.q[0].calculate_guidance(x, t, self.condition)) * self.marginal_prob_std(t)[1][..., None]
        return result
    
    def dpm_wrapper_sample(self, dim, batch_size, **kwargs):
        with torch.no_grad():
            init_x = torch.randn(batch_size, dim, device=self.device)
            return self.dpm_solver.sample(init_x, **kwargs).cpu().numpy()

    def calculateQ(self, s,a,t=None):
        if s is None:
            if self.condition.shape[0] == a.shape[0]:
                s = self.condition
            elif self.condition.shape[0] == 1:
                s = torch.cat([self.condition]*a.shape[0])
            else:
                assert False
        return self.q[0](a,s)
    
    def forward(self, x, t, condition=None):
        raise NotImplementedError

    def select_actions(self, states, diffusion_steps=15):
        self.eval()
        multiple_input=True
        with torch.no_grad():
            states = torch.FloatTensor(states).to(self.device)
            if states.dim == 1:
                states = states.unsqueeze(0)
                multiple_input=False
            num_states = states.shape[0]
            self.condition = states
            results = self.dpm_wrapper_sample(self.output_dim, batch_size=states.shape[0], steps=diffusion_steps, order=2)
            actions = results.reshape(num_states, self.output_dim).copy() # <bz, A>
            self.condition = None
        out_actions = [actions[i] for i in range(actions.shape[0])] if multiple_input else actions[0]
        self.train()
        return out_actions

    def sample(self, states, sample_per_state=16, diffusion_steps=15):
        self.eval()
        num_states = states.shape[0]
        with torch.no_grad():
            states = torch.FloatTensor(states).to(self.device)
            states = torch.repeat_interleave(states, sample_per_state, dim=0)
            self.condition = states
            results = self.dpm_wrapper_sample(self.output_dim, batch_size=states.shape[0], steps=diffusion_steps, order=2)
            actions = results[:, :].reshape(num_states, sample_per_state, self.output_dim).copy()
            self.condition = None
        self.train()
        return actions


class ScoreNet(ScoreBase): # sampling guidance model for reverse diffusion process
    def __init__(self, input_dim, output_dim, marginal_prob_std, embed_dim=32, **kwargs):
        super().__init__(input_dim, output_dim, marginal_prob_std, embed_dim, **kwargs)
        # The swish activation function
        self.act = lambda x: x * torch.sigmoid(x)
        self.pre_sort_condition = nn.Sequential(Dense(input_dim-output_dim, 32), SiLU())
        self.sort_t = nn.Sequential(
                        nn.Linear(64, 128),                        
                        SiLU(),
                        nn.Linear(128, 128),
                    )
        # The score function can also be interpreted as a gradient of an energy function in energy-based models. 
        # Here, the network learns how to adjust the data to lower the energy, which corresponds to moving toward regions of higher data density.
        self.down_block1 = Residual_Block(output_dim, 512)
        self.down_block2 = Residual_Block(512, 256)
        self.down_block3 = Residual_Block(256, 128)
        self.middle1 = Residual_Block(128, 128)
        self.up_block3 = Residual_Block(256, 256)
        self.up_block2 = Residual_Block(512, 512)
        self.last = nn.Linear(1024, output_dim)
        
    def forward(self, x, t, condition=None):
        embed = self.embed(t)
        
        if condition is not None: # ScoreNet conditions its output based on input condition which is energy distribution like 8 gaussians
            embed = torch.cat([self.pre_sort_condition(condition), embed], dim=-1)
        else:
            if self.condition.shape[0] == x.shape[0]:
                condition = self.condition
            elif self.condition.shape[0] == 1:
                condition = torch.cat([self.condition]*x.shape[0])
            else:
                assert False
            embed = torch.cat([self.pre_sort_condition(condition), embed], dim=-1)
        embed = self.sort_t(embed)
        d1 = self.down_block1(x, embed)
        d2 = self.down_block2(d1, embed)
        d3 = self.down_block3(d2, embed)
        u3 = self.middle1(d3, embed)
        u2 = self.up_block3(torch.cat([d3, u3], dim=-1), embed)
        u1 = self.up_block2(torch.cat([d2, u2], dim=-1), embed)
        u0 = torch.cat([d1, u1], dim=-1)
        h = self.last(u0)
        self.h = h
        # Normalize output
        return h / self.marginal_prob_std(t)[1][..., None]# output of ScoreNet is the learned score function which is used to guide the diffusion process, score function is learned by neural network