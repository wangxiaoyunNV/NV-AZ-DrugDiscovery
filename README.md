# NV-AZ-DrugDiscovery

## There are 3 energy guidance mechanisms in the targetdiff folder:
1) Van Der Waals
2) UFF
3) MMFF94

## The main files are:
- targetdiff/train_critic.py (entrypoint)
- targetdiff/models/molopt_score.py
- targetdiff/models/energy_predictor.py

Energy calculations are done in:
- Van Der Waals
  - modules/van_der_waals.py
- Force Field
  - guidance_plugins/forcefield.py 
  - guidance_plugins/utils/cloud2mol.py

## To run:
On the server, move train_critic.py to targetdiff/ directory, move evaluate_diffusion.py to targetdiff/ directory
Download pretrained model from [TargetDiff repo](https://github.com/guanjq/targetdiff) and move the uni_o2_bond.pt and pretrained_diffusion.pt files into the pretrained_models folder 

Run sampling: ```python train_critic.py configs/sampling.yml -i 1```

Run evaluation: ```python evaluate_diffusion.py --docking_mode vina_score --protein_root data/test_set/test_set ./outputs/```

Run hyperparameter tuning: ```python optuna_tuning.py```

## Main Arguments:
- guidance_weight
- activate_energy_time

## Code logic:
- train_critic.py --> molopt_score_model.py --> energy_predictor.py

### Train_critic.py
To toggle between TargetDiff + energy guidance v.s. TargetDiff without energy guidance just uncomment bottom function call and comment out the top function call in train_critic.py:
```ruby
        print(f"enable sample_diffusion_with_energy call: {torch.is_grad_enabled()}")
        generated_molecules_x_t = diffusion_model.sample_diffusion_with_energy(
            protein_pos=batch.protein_pos, 
            protein_v=batch.protein_atom_feature.float(), 
            batch_protein=batch_protein,
            init_ligand_pos=init_ligand_pos, 
            init_ligand_v=init_ligand_v, 
            batch_ligand=batch_ligand, 
            guidance_weight=guidance_weight, 
            energy_predictor=energy_predictor,
            num_steps=config.sample.num_steps, 
            center_pos_mode=config.sample.center_pos_mode, 
            pos_only=pos_only,
            activate_energy_time=activate_energy_time,
            tradeoff_coeff=tradeoff_coeff,
            clash_loss_coeff=clash_loss_coeff
        )

# to run targetdiff's sampling process --> this one works
        # generated_molecules_x_t = diffusion_model.sample_diffusion(
        #     protein_pos=batch.protein_pos,
        #     protein_v=batch.protein_atom_feature.float(),
        #     batch_protein=batch_protein,
        #     init_ligand_pos=init_ligand_pos,
        #     init_ligand_v=init_ligand_v,
        #     batch_ligand=batch_ligand,
        #     num_steps=config.sample.num_steps,
        #     pos_only=pos_only,
        #     center_pos_mode=config.sample.center_pos_mode
        # )
```
Function calls that are no longer used in train_critic.py (old code):
```ruby
def guided_diffusion_step(diffusion_model, energy_predictor, x_t, t, desired_energy, guidance_weight, offset, pos_traj, v_traj):
```
```ruby
def diffusion_process_with_energy_guidance(diffusion_model, energy_predictor, initial_noise, timesteps, desired_energy, guidance_weight):
```

### Molopt_score_model.py
main function:
```ruby
    def sample_diffusion_with_energy(self, protein_pos, protein_v, batch_protein,
                        init_ligand_pos, init_ligand_v, batch_ligand, guidance_weight, energy_predictor, tradeoff_coeff, clash_loss_coeff,
                        num_steps=None, center_pos_mode=None, pos_only=False, activate_energy_time=1000):
```

Toggling mode between Van Der Waals and Force Fields:
- just change mode = "forcefields" to mode = "vanDerWaals" if you want to switch
```ruby
            mode = "forcefields"
            if(mode == "vanDerWaals"):
                preds = self(
                    protein_pos=protein_pos,
                    protein_v=protein_v,
                    batch_protein=batch_protein,

                    init_ligand_pos=init_ligand_pos,
                    init_ligand_v=init_ligand_v,
                    batch_ligand=batch_ligand,
                    time_step=t
                )
            elif(mode == "forcefields"):
                with torch.no_grad():
                    preds = self(
                        protein_pos=protein_pos,
                        protein_v=protein_v,
                        batch_protein=batch_protein,

                        init_ligand_pos=init_ligand_pos,
                        init_ligand_v=init_ligand_v,
                        batch_ligand=batch_ligand,
                        time_step=t
                    )
```
Gradients are required for preds() in vanDerWaals since gradient computation is done through .backward()
Gradients not required for preds() in forcefields since gradient computation is done mathematically through numpy within energy_predictor.calcFF()

Main difference between 2 modes:
- vanDerWaals mode: energy_predictor.vanDerWaals is called and energy_pred.backward() is called to get the gradients of the predicted energy to update the ligand position at the next time step
```ruby
            if(mode == "vanDerWaals"):
                energy_pred, energies, previous_distance_vector, distances, protein_positions, ligand_positions, protein_centers, ligand_centers = energy_predictor.vanDerWaals(pos0_from_e.to(protein_pos.device), init_ligand_v, previous_distance_vector, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers, tradeoff_coeff, clash_loss_coeff) # x_0_pred is the initial predicted ligand position without injected noise 
```
- forcefield mode: energy_predictor.calcFF is called and directly computes the grad_batch which is used to update the ligand position at the next time step
```ruby
            elif(mode == "forcefields"):
energy_batch, grad_batch = energy_predictor.calcFF(pos0_from_e, init_ligand_v, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers)
```

### Energy_predictor.py
main functions:
```ruby
    def calcFF(self, init_ligand_pos, init_ligand_v, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers):
```
```ruby
    def vanDerWaals(self, init_ligand_pos, init_ligand_v, previous_distance_vector, distances, clash_losses, energies, protein_positions, ligand_positions, protein_centers, ligand_centers, tradeoff_coeff, clash_loss_coeff):
```

A list of screenshots and previous issues encountered and how they were fixed can be found at this [doc](https://docs.google.com/document/d/1tmzP0Ju9_atoUbv1i5n3Ri6054KRg4Grg-h-Kc9Xs7M/edit?usp=sharing).
