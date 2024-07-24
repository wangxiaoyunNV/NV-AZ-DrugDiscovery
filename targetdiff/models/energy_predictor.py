import torch
from modules.van_der_waals import compute_batch_clash_loss

class energyPredictor:
    def __init__(self, full_protein_pos, ori_x0, full_batch_protein, batch_ligand, energy_drift_opt):
        self.full_protein_pos = full_protein_pos
        self.ori_x0 = ori_x0
        self.full_batch_protein = full_batch_protein
        self.batch_ligand = batch_ligand
        self.energy_drift_opt = energy_drift_opt
    
    def vanDerWaals(self):
        # heuristic / van der waals equation goes here
        if self.energy_drift_opt is not None:
            for drift in self.energy_drift_opt:
                if drift['type'] == 'clash':
                    energy = compute_batch_clash_loss(
                        self.full_protein_pos, self.ori_x0, self.full_batch_protein, self.batch_ligand,
                        sigma=drift['sigma'], surface_ct=drift['gamma'])
        
        return energy

        # if energy_drift_opt is not None:
        #     all_energy_grad = 0.
        #     xt = ligand_pos
        #     xt.requires_grad = True

        #     for drift in energy_drift_opt:
        #         energy_grad = 0.
        #         if drift['type'] == 'clash':
        #             with torch.enable_grad():
        #                 ori_x0 = xt + offset[batch_ligand]
        #                 # energy = guidance.compute_batch_clash_loss(
        #                 energy = compute_batch_clash_loss(
        #                     full_protein_pos, ori_x0, full_batch_protein, batch_ligand,
        #                     sigma=drift['sigma'], surface_ct=drift['gamma'])
        #                 energy_grad = torch.autograd.grad(energy, xt)[0]
        #                 if drift.get('scale', False):
        #                     energy_grad *= extract(self.pos_score_coef, t, batch_ligand)
        #         else:
        #             raise ValueError(drift['type'])
        #         # print(f"energy type: {drift['type']} grad norm: {energy_grad.norm(p=2)}")
        #         all_energy_grad += energy_grad
        #     pos_model_mean -= all_energy_grad