#!/bin/bash

is_float() {
  [[ $1 =~ ^-?[0-9]*\.?[0-9]+$ ]]
}

dataset_path="../edm/dataset/pdbbind"
output_path="./results/guidance"

OPTIONS=$(getopt -o g --long use-glide -- "$@")
# OPTIONS=$(getopt -o g,f: --long use-glide,file: -- "$@")
# $? checks if getopt failed
if [ $? -ne 0 ]; then
  echo "Incorrect options provided"
  exit 1
fi

# This line is necessary to reorder the arguments as per the getopt result
eval set -- "$OPTIONS"

use_glide=0

# Parse the options
while true; do
  case "$1" in
    -g | --use-glide)
      use_glide=1
      shift ;;
    #-f | --file)
    #  filename="$2"
    #  shift 2 ;;
    --)
      shift
      break ;;
    *)
      echo "Invalid option: $1"
      exit 1 ;;
  esac
done


#for x in $(ls ../edm/dataset/pdbbind); do
test=( 5zcu )
for x in ${test[@]}; do
  out_path="${output_path}/${x}";
  mkdir -p $out_path;
  n_atoms=$(python ../edm/src/utils/count_atoms.py $dataset_path/$x/ligand.sdf)
  i=0;
  echo "----------";
  echo "Generating ligands for protein ${x}";
  
  # optimize mols
  echo " --> Optimizing molecules with FF";
  echo "   - Copying generated_mols.sdf to mols_raw.sdf...";
  cp $out_path/generated_mols.sdf $out_path/mols_raw.sdf
  echo "   - Running postoptimization.py...";
  python  postoptimization.py "${dataset_path}/${x}/protein.pdb" "${out_path}/mols_raw.sdf" "${out_path}/opt_mols_raw.sdf";
  echo "   - Optimization complete.";
  
  # keep only largest fragments
  echo "   - Removing fragments from mols_raw.sdf...";
  python src/guidance_plugins/utils/remove_fragments.py "${out_path}/mols_raw.sdf" "${out_path}/mols.sdf";
  echo "   - Removing fragments from opt_mols_raw.sdf...";
  python src/guidance_plugins/utils/remove_fragments.py "${out_path}/opt_mols_raw.sdf" "${out_path}/opt_mols.sdf";

  # saving figures
  echo " --> Saving pngs";
  python ../edm/src/utils/plot_mols.py "${dataset_path}/${x}/ligand.sdf" "${out_path}/mols.sdf" "${out_path}/mols.png";
  python ../edm/src/utils/plot_mols.py "${dataset_path}/${x}/ligand.sdf" "${out_path}/opt_mols.sdf" "${out_path}/opt_mols.png";
      
  echo " --> Computing interactions";
  python ../edm/compute_interactions.py "${dataset_path}/${x}/protein.pdb" "${out_path}/mols.sdf" "${out_path}/mols_interactions.csv";
  python ../edm/compute_interactions.py "${dataset_path}/${x}/protein.pdb" "${out_path}/opt_mols.sdf" "${out_path}/opt_mols_interactions.csv";
  
  if [ $use_glide -eq 1 ]; then
    echo " --> Computing docking scores with GLIDE";
    python ../edm/compute_docking_scores.py "${dataset_path}/${x}/grid.zip" "${out_path}/mols.sdf" "${out_path}/mols_docking";
    python ../edm/compute_docking_scores.py "${dataset_path}/${x}/grid.zip" "${out_path}/opt_mols.sdf" "${out_path}/opt_mols_docking";
    echo " --> Done";
  fi
  echo " --> Computing docking scores with VINA";
  obabel "${dataset_path}/${x}/protein.pdb"  -O "${out_path}/protein.pdbqt"  -xr  -p 7.4 --partialcharge eem
  obabel -isdf "${out_path}/mols.sdf" -opdbqt -h -O "${out_path}/mols.pdbqt"
  obabel -isdf "${out_path}/opt_mols.sdf" -opdbqt -h -O "${out_path}/opt_mols.pdbqt"
  mkdir -p "${out_path}/mols_vina"
  mkdir -p "${out_path}/opt_mols_vina"
  
  ./src/guidance_plugins/autodock_vina_1_1_2_linux_x86/bin/vina_split --input "${out_path}/mols.pdbqt" --ligand "${out_path}/mols_vina/ligand"
  ./src/guidance_plugins/autodock_vina_1_1_2_linux_x86/bin/vina_split --input "${out_path}/opt_mols.pdbqt" --ligand "${out_path}/opt_mols_vina/ligand"
  for ligand in ${out_path}/mols_vina/*.pdbqt; do
    scorefilename="${ligand%.*}"_score.txt
    rm -f $scorefilename
    ./src/guidance_plugins/autodock_vina_1_1_2_linux_x86/bin/vina --receptor $out_path/protein.pdbqt --ligand $ligand --score_only | grep "Affinity" > $scorefilename
  done
  for ligand in ${out_path}/opt_mols_vina/*.pdbqt; do
    scorefilename="${ligand%.*}"_score.txt
    rm -f $scorefilename
    ./src/guidance_plugins/autodock_vina_1_1_2_linux_x86/bin/vina --receptor $out_path/protein.pdbqt --ligand $ligand --score_only | grep "Affinity" > $scorefilename
  done
  echo " --> Done";
  echo "----------";
  i=$((i+1));
done;
