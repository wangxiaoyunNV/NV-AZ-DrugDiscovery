#!/bin/bash


declare -a steps=(0 100 250 500);

dataset_path="../../../Datasets/PDBBindOriginalCleaned/cleaned_dataset";

#for x in $(seq 1 1); do
#  x="5zcu";
for x in $(ls dataset/pdbbind); do
  n_atoms=$(python src/utils/count_atoms.py dataset/pdbbind/$x/ligand.sdf);
  i=0;
  echo "----------";
  echo "Generating ligands for protein ${x}";
  for step in "${steps[@]}"; do 
    echo " --> Guidance starting at step: ${step}";
    out_path="evaluation/${x}/${step}";
    mkdir -p $out_path;
    if [ ! -f "${out_path}/16_${n_atoms}_10.00_000.npy" ]; then
      if [ "$i" -eq 0 ]; then
        python conditional_sample_mols.py --checkpoint checkpoints/conditional_model_updates_487_epochs.ckpt --protein "dataset/pdbbind/${x}"  --n-molecules 16 --n-atoms $n_atoms --output-dir $out_path --beta=10 --guidance-time=$step --device cuda --x0-guidance
      else
        python conditional_sample_mols.py --checkpoint checkpoints/conditional_model_updates_487_epochs.ckpt --protein "dataset/pdbbind/${x}"  --n-molecules 16 --n-atoms $n_atoms --output-dir $out_path --beta=10 --guidance-time=$step --device cuda --x0-guidance --xt "evaluation/${x}/0/16_${n_atoms}_10.00_000_trj.npy"
      fi;
      
      # convert clouds to mols 
      echo " --> Converting point clouds to molecules";
      python src/guidance_plugins/utils/cloud2mol.py "${out_path}/16_${n_atoms}_10.00_000.npy" "${out_path}/mols.sdf"
      
      # optimize mols
      echo " --> Optimizing molecules with FF";
      python src/guidance_plugins/local_minimization.py "dataset/pdbbind/${x}/protein.pdb" "${out_path}/mols.sdf" "${out_path}/opt_mols.sdf";

      # saving figures
      echo " --> Saving pngs";
      python src/utils/plot_mols.py "${dataset_path}/${x}/ligand.sdf" "${out_path}/mols.sdf" "${out_path}/mols.png";
      python src/utils/plot_mols.py "${dataset_path}/${x}/ligand.sdf" "${out_path}/opt_mols.sdf" "${out_path}/opt_mols.png";
      
      echo " --> Computing interactions";
      python compute_interactions.py "${dataset_path}/${x}/protein.pdb" "${out_path}/mols.sdf" "${out_path}/mols_interactions.csv";
      python compute_interactions.py "${dataset_path}/${x}/protein.pdb" "${out_path}/opt_mols.sdf" "${out_path}/opt_mols_interactions.csv";

      echo " --> Computing docking scores";
      python compute_docking_scores.py "${dataset_path}/${x}/grid.zip" "${out_path}/mols.sdf" "${out_path}/mols_docking";
      python compute_docking_scores.py "${dataset_path}/${x}/grid.zip" "${out_path}/opt_mols.sdf" "${out_path}/opt_mols_docking";
      echo " --> Done";
      echo "----------";
    fi;
    i=$((i+1));
  done;
done;
