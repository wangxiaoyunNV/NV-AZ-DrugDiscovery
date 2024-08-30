from pathlib import Path
import argparse
import importlib
import os

import torch
import numpy as np
from tqdm.auto import tqdm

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


ATOM_TYPE_DICT = {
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
    0: 0,
}

ATOM_DICT = np.zeros(max(ATOM_TYPE_DICT) + 1, dtype=np.float32)
INV_ATOM_DICT = np.zeros(len(ATOM_TYPE_DICT), dtype=np.float32)

for k in ATOM_TYPE_DICT:
    ATOM_DICT[k] = ATOM_TYPE_DICT[k]
    INV_ATOM_DICT[ATOM_TYPE_DICT[k]] = k


def conditioned_sample(
    denoiser, 
    protein_pocket,
    ddpm_con, 
    ddpm_cat, 
    T,
    n_examples,
    n_atoms, 
    device,
):
    num_atoms = denoiser.n_classes
    
    xt_pos = (
        torch.normal(
            torch.zeros(n_examples, n_atoms, 3),
            torch.ones(n_examples, n_atoms, 3),
        )
        .float()
        .to(device)
    )
    xt_pos = xt_pos + compute_repulsion_term(xt_pos, n_atoms)
    
    y_pos = torch.tensor(protein_pocket[...,:3][None]).float()
    y_cat = torch.tensor(protein_pocket[...,3:][None]).float()
    
    y_pos = y_pos.repeat(n_examples, 1, 1).to(device)
    y_cat = y_cat.repeat(n_examples, 1, 1).to(device)
    
    y_mask = torch.zeros(y_pos.shape[:-1], dtype=torch.bool, device=device)
    
    com = y_pos.sum(axis=-2, keepdims=True) / (~y_mask).sum(-1, keepdims=True).unsqueeze(-1)
    y_pos = y_pos - com

    y = torch.cat((y_pos, y_cat), dim=-1)
    
    xt_cat = (
        torch.randint(1, num_atoms, size=(n_examples, n_atoms, 1))
        .float()
        .to(device)
    )
    xt = torch.cat((xt_pos, xt_cat), dim=-1)
    lig_mask = torch.zeros((n_examples, n_atoms), dtype=torch.bool, device=device)
    
    for i in tqdm(range(T - 1, 0, -1)):
        t = torch.from_numpy(np.array([i])).to(device)
        with torch.no_grad():
            x0_hat_pos, x0_hat_cat = denoiser(xt, y, t, lig_mask, y_mask)
        
        xt_minus_1_pos = ddpm_con.sample_diffusion_step(
            x0_hat_pos, xt_pos, t, lig_mask, deterministic=True
        )
        xt_minus_1_cat = ddpm_cat.sample_diffusion_step(
            [x0_hat_cat], xt_cat.long(), t, lig_mask
        )
        xt_pos = xt_minus_1_pos.float()
        xt_cat = xt_minus_1_cat[0].argmax(axis=-1, keepdims=True)
        xt = torch.cat((xt_pos, xt_cat.float()), dim=-1)
    
    # this typically produces better results!
    with torch.no_grad():
        x0_hat_pos, x0_hat_cat = denoiser(xt, y, t, lig_mask, y_mask)

    xt_pos = x0_hat_pos.float()
    xt_cat = x0_hat_cat.argmax(axis=-1, keepdims=True)
    xt = torch.cat((xt_pos, xt_cat.float()), dim=-1)

    xt[...,:3] = xt[...,:3] + com
    return xt.cpu().numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--protein-pocket", type=str, default=None)
    parser.add_argument("--n-molecules", type=int, default=100)
    parser.add_argument("--n-atoms", type=int, default=None)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--beta", type=float, default=0)
    parser.add_argument("--start_t", type=int, default=0)
    parser.add_argument("--x0-guidance", action="store_true", default=False)

    args = parser.parse_args()

    n_mols = args.n_molecules
    n_atoms = args.n_atoms

    # Load protein pocket
    protein_ligand = np.load(Path(args.protein_pocket) / "pocket.npy", allow_pickle=True)[()]
    protein_pocket = protein_ligand["ppX"][...,:4]
    protein_pocket[...,-1] = ATOM_DICT[protein_pocket[..., -1].astype(np.int64)]
    # End loading
    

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
    ddpm_cat = MultiCategoricalDiffusionSampler(
        args.steps, categorical_dims=[model.n_classes]
    ).to(device)

    print(f"Generating {n_mols} mols with {n_atoms} atoms")
    if args.x0_guidance:
        print("Using guidance on x0")

    samples = conditioned_sample(
        model,
        protein_pocket,
        ddpm_con,
        ddpm_cat,
        args.steps,
        n_mols,
        n_atoms,
        device,
        #args.start_t,
        #args.beta,
        #guidance_on_x0=args.x0_guidance,
    )
    samples[..., 3] = INV_ATOM_DICT[samples[..., 3].astype(np.int32)]
    out_fn_prefix = f"{n_mols:02d}_{n_atoms:02d}_{args.beta:.2f}"
    fn_count = 0
    while os.path.exists(str(out_dir / f"{out_fn_prefix}_{fn_count:03d}.npy")):
        fn_count += 1
    np.save(str(out_dir / f"{out_fn_prefix}_{fn_count:03d}.npy"), samples)
    #np.save(
    #    str(out_dir / f"{out_fn_prefix}_{fn_count:03d}_trajectory.npy"),
    #    energy_trajectory,
    #)
    print(f'{str(out_dir / f"{out_fn_prefix}_{fn_count:03d}.npy")} is saved')
    #print(f'{str(out_dir / f"{out_fn_prefix}_{fn_count:03d}_trajectory.npy")} is saved')

    # energy_batch, _ = forcefield.score(
    #     samples[..., :3], samples[..., 3, np.newaxis], require_grad=False
    # )
    # print(f"Mean energy : {np.mean(energy_batch)}")
    # print(f"Finished generating {n_mols} samples")