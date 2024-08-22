from posecheck import PoseCheck
import os
import argparse



def posecheck_one2one(data_path):
    # used for one protein to one ligand
    # read all folders in the directory
    for folder in os.listdir(data_path):
        # Initialize the PoseCheck object
        pc = PoseCheck()
        print(f"Reading folder: {folder}")
        # read all files in the folder
        for file in os.listdir(f'{data_path}/{folder}'):
            # list the name of .pdb files
            if file.endswith('.pdb'):
            # read the pdb file
                try:
                    pc.load_protein_from_pdb( f'{data_path}/{folder}/{file}')
                    print(f"Reading protein file: {file}")
                except:
                    print("An error occured when reading the protein file")

            # list the name of .sdf files
            if file.endswith('.sdf'):
            # read the sdf file
                try:
                    pc.load_ligands_from_sdf(f'{data_path}/{folder}/{file}')
                    print(f"Reading ligand file: {file}")
                except:
                    print("An error occured when reading the ligand file")

            # add try and except block to handle exceptions
        try:
            # Check for clashes in the molecule 
            clashes = pc.calculate_clashes()
            print(f"Number of clashes in example molecule: {clashes[0]}")

            # Check for strain
            strain = pc.calculate_strain_energy()
            print(f"Strain energy of example molecule: {strain[0]}")

            # Check for interactions
            interactions = pc.calculate_interactions()
            print(f"Interactions of example molecule: {interactions}")
        except:
            print("An error occured")
            
        # continue to the next file
        continue



def posecheck_one2many(data_path):
    # used for one protein to many ligands
    # read all folders in the directory
    for folder in os.listdir(data_path):
        # Initialize the PoseCheck object
        pc = PoseCheck()
        print(f"Reading folder: {folder}")
        # read all files in the folder
        for file in os.listdir(f'{data_path}/{folder}'):
            if file.endswith('.pdb'):
            # read the pdb file
                try:
                    pc.load_protein_from_pdb( f'{data_path}/{folder}/{file}')
                    print(f"Reading protein file: {file}")
                except:
                    print("An error occured when reading the protein file")


        
        for file in os.listdir(f'{data_path}/{folder}'):
            #success_read = 0
            # list the name of .sdf files
            if file.endswith('.sdf'):
            # read the sdf file
                try:
                    pc.load_ligands_from_sdf(f'{data_path}/{folder}/{file}')
                    print(f"Reading ligand file: {file}")
                    success_read = 1
                    
                except:
                    print("An error occured when reading the ligand file")
                    success_read = 0

                
                if success_read ==1:
                    try:
                         # Check for clashes in the molecule 
                        clashes = pc.calculate_clashes()
                        print(f"Number of clashes in example molecule: {clashes[0]}")

                        # Check for strain
                        strain = pc.calculate_strain_energy()
                        print(f"Strain energy of example molecule: {strain[0]}")

                        # Check for interactions
                        interactions = pc.calculate_interactions()
                        print(f"Interactions of example molecule: {interactions}")
                    except:
                        print("An error occured")
            
                    # continue to the next file
                    continue


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # set the default path to the dataset as the current directory
    parser.add_argument('--dataset', type=str, default='.')
    args = parser.parse_args()

    # Initialize the PoseCheck object
    pc = PoseCheck()
    posecheck_one2many(args.dataset) 





            
