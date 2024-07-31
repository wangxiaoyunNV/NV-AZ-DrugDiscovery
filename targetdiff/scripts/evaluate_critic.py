import torch
import numpy as np

energy_guided_sampled_mols = torch.load('../targetdiff/outputs/result_1.pt')

### Taken from TargetDiff Evaluation Function ###
def print_results(results, show_vina=True):
    qed = [r['chem_results']['qed'] for r in results]
    sa = [r['chem_results']['sa'] for r in results]
    mol_size = [r['mol'].GetNumAtoms() for r in results]
    print('Num results: %d' % len(results))
    if show_vina:
        vina_score_only = [x['vina']['score_only'][0]['affinity'] for x in results]
        vina_min = [x['vina']['minimize'][0]['affinity'] for x in results]
        vina_dock = [r['vina']['dock'][0]['affinity'] for r in results]
        print('[Vina Score] Avg: %.2f | Med: %.2f' % (np.mean(vina_score_only), np.median(vina_score_only)))
        print('[Vina Min]   Avg: %.2f | Med: %.2f' % (np.mean(vina_min), np.median(vina_min)))
        print('[Vina Dock]  Avg: %.4f | Med: %.4f' % (np.mean(vina_dock), np.median(vina_dock)))
        
    print('[QED]  Avg: %.4f | Med: %.4f' % (np.mean(qed), np.median(qed)))
    print('[SA]   Avg: %.4f | Med: %.4f' % (np.mean(sa), np.median(sa)))
    print('[Size] Avg: %.4f | Med: %.4f' % (np.mean(mol_size), np.median(mol_size)))

energy_guided_sampled_mols_docked = [r for pr in energy_guided_sampled_mols for r in pr]
print_results(energy_guided_sampled_mols_docked)


''' result_1.pt saves in this format: 
    generated_molecules_x_t = {
        protein_pos
        protein_v
        batch_protein
        init_ligand_pos
        init_ligand_v
        batch_ligand
    }

1. Call evaluate_diffusion.py to evaluate metrics like Vina Score
2. The file loads generated molecules from result_*.pt which contain predicted ligand positions 
3. For each file:
    a) extracts predicted ligand positions and velocities
    b) performs stability checks
    c) calculates bond distances 
    d) reconstructs molecules
4. depending on --docking_mode argument, Vina score is evaluated with either QVinaDockingTask or VinaDockingTask

Output:
1. Logging Information --> to console and log file
- Reconstruction and Stability Metrics:
    - Fraction of stable molecules and atoms.
    - Fraction of successfully reconstructed and evaluated molecules. 
    - Fraction of complete molecules (without invalid SMILES).
- Bond Distance Metrics:
    - JS (Jensen-Shannon) bond distances of complete molecules.
    - Pair distance profiles and JS metrics for successful molecules.
- Atom Type Metrics:
    - JS divergence for atom type distribution.
- Chemical Properties:
    - QED (Quantitative Estimate of Drug-likeness): Mean and median values.
    - SA (Synthetic Accessibility): Mean and median values.
- Vina Docking Scores:
    - For qvina mode: Average and median Vina scores.
    - For vina_score and vina_dock modes: Average and median values for score_only, minimize, and optionally dock scores.
- Ring Size Distribution:
    - Ratio of molecules containing rings of various sizes (3 to 9 atoms).

2. Visualization
- Pair Distance Histograms: If the --save argument is True, the script generates and saves histograms of pair distances for successful molecules.

3. Results File
- Metrics File: The script saves a .pt file containing:
    - Stability Metrics: Including fractions of stable molecules and atoms.
    - Bond Lengths: All bond distances and profiles.
    - All Results: The detailed results including the reconstructed molecules, their SMILES representations, ligand filenames, predicted positions, velocities, chemical results, and Vina results.
'''