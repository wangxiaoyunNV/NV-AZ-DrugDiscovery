import torch

# Ligand residue locations: a_i in R^3. Receptor: b_j in R^3
# Ligand: G_l(x) = -sigma * ln( \sum_i  exp(- ||x - a_i||^2 / sigma)  ), same for G_r(x)
# Ligand surface: x such that G_l(x) = surface_ct
# Other properties: G_l(a_i) < 0, G_l(x) = infinity if x is far from all a_i
# Intersection of ligand and receptor: points x such that G_l(x) < surface_ct && G_r(x) < surface_ct
# Intersection loss: IL = \avg_i max(0, surface_ct - G_r(a_i)) + \avg_j max(0, surface_ct - G_l(b_j))
def G_fn(protein_coords, x, sigma):
    # protein_coords: (n,3) , x: (m,3), output: (m,)
    # print(f"protein_coords: {protein_coords}")
    # print(f"x: {x}")
    # print(f"protein_coords.view(): {protein_coords.view(1, -1, 3)}")
    # print(f"x.view(): {x.view(-1, 1, 3)}")
    # print(f"sum: {-torch.sum((protein_coords.view(1, -1, 3) - x.view(-1, 1, 3)) ** 2, dim=2) / float(sigma)}")
    e = torch.exp(-torch.sum((protein_coords.view(1, -1, 3) - x.view(-1, 1, 3)) ** 2, dim=2) / float(sigma))  # (m, n)
    # print(f"e: {e}")
    # print(f"sigma: {sigma}")
    return -sigma * torch.log(1e-3 + e.sum(dim=1))


def compute_body_intersection_loss(protein_coords, ligand_coords, sigma, surface_ct):
    loss = torch.mean(torch.clamp(surface_ct - G_fn(protein_coords, ligand_coords, sigma), min=0))
    # print(f"body_intersection_loss: {loss}")
    return loss

# def compute_batch_clash_loss(protein_pos, pred_ligand_pos, batch_protein, batch_ligand, sigma=25, surface_ct=10): # sigma might be the strenght of guidance --> it was set to 2 in decompdiff config file
# def compute_batch_clash_loss(protein_pos, pred_ligand_pos, batch_protein, batch_ligand, sigma=2, surface_ct=4):
def compute_batch_clash_loss(protein_pos, pred_ligand_pos, batch_protein, batch_ligand, sigma=1000, surface_ct=4):
    loss_clash = torch.tensor(0., device=protein_pos.device)
    # loss_clash = torch.rand(1, device=protein_pos.device)
    num_graphs = batch_ligand.max().item() + 1
    for i in range(num_graphs):
        # print("iteration: " + str(i))
        p_pos = protein_pos[batch_protein == i]
        l_pos = pred_ligand_pos[batch_ligand == i]
        loss_clash += compute_body_intersection_loss(p_pos, l_pos, sigma=sigma, surface_ct=surface_ct)
    # print(f"loss_clash: {loss_clash}")
    return loss_clash