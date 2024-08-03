import importlib
import yaml
import argparse
import pickle
import os

from tqdm import tqdm
import numpy as np
import torch
from pathlib import Path

from src.ddpm import ContinuosDiffusionSampler
from src.ddpm import MultiCategoricalDiffusionSampler


def compute_repulsion_term(x_t, n_atoms, lambda_=0.05):
    d_mask = 1 - torch.eye(n_atoms, device=x_t.device)[None]
    r = x_t[:, :, None] - x_t[:, None]
    n = torch.linalg.norm(r, axis=-1, keepdims=True)
    n[n < 1e-3] = 1e-3
    d = lambda_ / torch.sqrt((torch.sum(r**2, axis=-1) + 1e-3))
    d = d * d_mask
    repulsion_term = (r / n * d[..., None]).sum(axis=-2)
    return repulsion_term


def sample(denoiser, ddpm_con, ddpm_cat, T, n_examples, n_atoms, device):
    num_atoms = denoiser.n_classes
    with torch.no_grad():
        xt_pos = (
            torch.normal(
                torch.zeros(n_examples, n_atoms, 3),
                torch.ones(n_examples, n_atoms, 3),
            )
            .float()
            .to(device)
        )
        xt_pos = xt_pos + compute_repulsion_term(xt_pos, n_atoms)
        xt_pos = xt_pos - xt_pos.mean(axis=-2, keepdims=True)
        xt_cat = (
            torch.randint(1, num_atoms, size=(n_examples, n_atoms, 1))
            .float()
            .to(device)
        )
        xt = torch.cat((xt_pos, xt_cat), dim=-1)
        mask = torch.zeros((n_examples, n_atoms), dtype=torch.bool).to(device)

        for i in tqdm(range(T - 1, 0, -1)):
            t = torch.from_numpy(np.array([i])).to(device)
            x0_hat_pos, x0_hat_cat = denoiser(xt, t, mask)
            x0_hat_pos = x0_hat_pos - x0_hat_pos.mean(axis=-2, keepdims=True)
            xt_minus_1_pos = ddpm_con.sample_diffusion_step(
                x0_hat_pos, xt_pos, t, mask, deterministic=True
            )
            xt_minus_1_cat = ddpm_cat.sample_diffusion_step(
                [x0_hat_cat], xt_cat.long(), t, mask
            )

            xt_pos = xt_minus_1_pos.float()
            xt_pos = xt_pos - xt_pos.mean(axis=-2, keepdims=True)
            xt_cat = xt_minus_1_cat[0].argmax(axis=-1, keepdims=True)
            xt = torch.cat((xt_pos, xt_cat.float()), dim=-1)
        x0_hat_pos, x0_hat_cat = denoiser(xt, t, mask)
        xt_pos = x0_hat_pos
        xt_cat = x0_hat_cat.argmax(axis=-1, keepdims=True)
        xt = torch.cat((xt_pos, xt_cat.float()), dim=-1)
        
        return xt.cpu().detach().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-molecules", type=int, default=100)
    parser.add_argument("--n-atoms", type=int, default=None)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--output-dir", type=str, default=None)
    

    args = parser.parse_args()

    n_mols = args.n_molecules
    n_atoms = args.n_atoms
     
    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    print(f"Saving the sampled mols in {str(out_dir)}")

    checkpoint = torch.load(args.checkpoint, map_location=torch.device("cpu"))

    model_name = checkpoint["model_type"]
    model_class = getattr(
        importlib.import_module(f"src.models.{model_name.lower()}.model"), model_name
    )
    device = args.device
    
    model = model_class.load_from_checkpoint(checkpoint, device)
    print(f"{model_name} model loaded on {device}")
    
    model = model.eval()

    ddpm_con = ContinuosDiffusionSampler(args.steps).to(device)
    ddpm_cat = MultiCategoricalDiffusionSampler(args.steps, categorical_dims=[model.n_classes]).to(
        device
    )

    print(f"Generating {n_mols} mols with {n_atoms} atoms")

    samples = sample(model, ddpm_con, ddpm_cat, args.steps, n_mols, n_atoms, device)

    atom_type_dict = {
      1: 1,
      6: 2,
      7: 3,
      8: 4,
      9: 5,
      14: 6,
      15: 7,
      16: 8,
      17: 9,
      35: 10,
      53: 11,
      0: 0
    }

    inv_atom_dict = np.zeros(len(atom_type_dict) , dtype=np.float32)
    for k in atom_type_dict:
        inv_atom_dict[atom_type_dict[k]] = k
    samples[..., 3] = inv_atom_dict[samples[..., 3].astype(np.int32)]

    np.save(str(out_dir / f"{n_mols:02d}_{n_atoms:02d}.npy"), samples)
    
    print(f"Finished generating {n_mols} samples")
