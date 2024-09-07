#!/bin/bash


declare -a steps=(500 250 100 0);

# for x in $(seq 1 1); do
#   x="5zcu";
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
        python conditional_sample_mols.py --checkpoint checkpoints/conditional_model_updates_487_epochs.ckpt --protein "dataset/pdbbind/${x}"  --n-molecules 16 --n-atoms $n_atoms --output-dir $out_path --beta=10 --guidance-time=$step --device cuda --x0-guidance --xt-time ${steps[$((i-1))]} --xt "evaluation/${x}/${steps[$((i-1))]}/16_${n_atoms}_10.00_000_trj.npy"
      fi;
      # convert clouds to mols 
      echo " --> Converting point clouds to molecules";
      python src/guidance_plugins/utils/cloud2mol.py "${out_path}/16_${n_atoms}_10.00_000.npy" "${out_path}/mols.sdf"
      # optimize mols
      echo " --> Optimizing molecules with FF";
      python src/guidance_plugins/local_minimization.py "dataset/pdbbind/${x}/protein.pdb" "${out_path}/mols.sdf" "${out_path}/opt_mols.sdf";
      echo " --> Done";
      echo "----------";
    fi;
    i=$((i+1));
  done;
done;