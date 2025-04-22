import random

from rdkit import Chem
from rdkit.Geometry import Point3D
from torch.utils.data import DataLoader, Sampler
import numpy as np
import torch


_T = torch.Tensor


def to_rdkit(x, c, a):
    bond_types = {
      1: Chem.BondType.SINGLE,
      2: Chem.BondType.DOUBLE,
      3: Chem.BondType.TRIPLE,
      4: Chem.BondType.AROMATIC,
    }
    
    mol = Chem.RWMol()
    for atom_num, charge in c:
        atom = Chem.Atom(int(atom_num))
        atom.SetFormalCharge(int(charge))
        mol.AddAtom(atom)

    frontier = set()
    for (i,j) in zip(*np.where(a)):
        if (not (int(i), int(j)) in frontier) and (not (int(j), int(i)) in frontier):
            v = a[i,j]
            mol.AddBond(int(i), int(j), order=bond_types[v])
            frontier.add((int(i), int(j)))
            frontier.add((int(j), int(i)))
    
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, (_x, _y, _z) in enumerate(x):
        conf.SetAtomPosition(i, Point3D(float(_x), float(_y), float(_z)))
    mol.AddConformer(conf, assignId=True)
    mol = Chem.Mol(mol)
    mol.UpdatePropertyCache()
    Chem.GetSSSR(mol)
    return mol


class FixedStartSampler(Sampler):
    def __init__(self, dataset, batch_size, seed, start_epoch=0, start_batch=0):
        state = np.random.get_state()

        start_index = start_batch * batch_size
        indices = np.arange(len(dataset))
        np.random.seed((seed + start_epoch) % (2**32-1))
        np.random.shuffle(indices)
        self.indices = indices[start_index:]

        np.random.set_state(state)
        

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def get_dataloader(dataset, batch_size, start_epoch, start_batch, seed=None, drop_last=True):
    sampler = FixedStartSampler(dataset, batch_size, seed, start_epoch, start_batch)
    collate_fn = None
    if hasattr(dataset.__class__, "collate_fn"): 
        collate_fn = dataset.__class__.collate_fn
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=drop_last, shuffle=False, collate_fn=collate_fn)


# def one_hot_encode_tensor(indices: _T, vocab_size: int) -> _T:
#     """Create one-hot encodings from indices

#     Args:
#         indices (torch.Tensor): Indices into one-hot vectors, shape [*, L]
#         vocab_size (int): Length of returned vectors

#     Returns:
#         torch.Tensor: One-hot encoded vectors, shape [*, L, vocab_size]
#     """

#     one_hot_shape = (*indices.shape, vocab_size)
#     one_hots = torch.zeros(one_hot_shape, dtype=torch.int64, device=indices.device)
#     one_hots.scatter_(-1, indices.unsqueeze(-1), 1)
#     return one_hots


# def inter_distances(coords1, coords2, sqrd=False, eps=1e-6):
#     # TODO add checks and doc

#     # Create fake batch dim if unbatched
#     unbatched = False
#     if len(coords1.size()) == 2:
#         coords1 = coords1.unsqueeze(0)
#         coords2 = coords2.unsqueeze(0)
#         unbatched = True

#     coord_diffs = coords1.unsqueeze(2) - coords2.unsqueeze(1)
#     sqrd_dists = torch.sum(coord_diffs * coord_diffs, dim=3)
#     sqrd_dists = sqrd_dists.squeeze(0) if unbatched else sqrd_dists

#     if sqrd:
#         return sqrd_dists

#     return torch.sqrt(sqrd_dists + eps)

# def bonds_from_adj(adj_matrix, lower_tri=True):
#     """Flatten an adjacency matrix into a 1D edge representation

#     Args:
#         adj_matrix (torch.Tensor): Adjacency matrix, can be batched or not, shape [batch_size, num_nodes, num_nodes].
#             Each item in the matrix corrsponds to the bond type and will be placed into index 2 on dim 1 in bonds.
#         lower_tri (bool): Whether to only consider bonds which sit in the lower triangular of adj_matrix.

#     Returns:
#         An bond list tensor, shape [batch_size, num_bonds, 3]. If an item is a padding bond index 2 on the last 
#             dimension will be 0.
#     """

#     batched = True
#     if len(adj_matrix.shape) == 2:
#         adj_matrix = adj_matrix.unsqueeze(0)
#         batched = False

#     if lower_tri:
#         adj_matrix = torch.tril(adj_matrix, diagonal=-1)

#     bonds = []
#     for adj in list(adj_matrix):
#         bond_indices = adj.nonzero()
#         bond_types = adj[bond_indices[:, 0], bond_indices[:, 1]]
#         bond_list = torch.cat((bond_indices, bond_types.unsqueeze(-1)), dim=-1)
#         bonds.append(bond_list)

#     # Bonds will be padded with 0s so the bond type will tell whether the bond is real or not
#     bonds = pad_tensors(bonds, pad_dim=0)
#     if not batched:
#         bonds = bonds.squeeze(0)

#     return bonds

# def pad_tensors(tensors: list[_T], pad_dim: int = 0) -> _T:
#     """Pad a list of tensors with zeros

#     All dimensions other than pad_dim must have the same shape. A single tensor is returned with the batch dimension
#     first, where the batch dimension is the length of the tensors list.

#     Args:
#         tensors (list[torch.Tensor]): List of tensors
#         pad_dim (int): Dimension on tensors to pad. All other dimensions must be the same size.

#     Returns:
#         torch.Tensor: Batched, padded tensor, if pad_dim is 0 then shape [B, L, *] where L is length of longest tensor.
#     """

#     if pad_dim != 0:
#         # TODO
#         raise NotImplementedError()
    
#     padded = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
#     return padded

def set_seed(seed):
    # Python's built-in random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # If you use multi-GPU

    # Ensure deterministic behavior in PyTorch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
