import optuna
import optuna.visualization as vis
from train_critic import train_critic_sampler
from evaluate_diffusion import score_energy_guided_diffusion
import logging

# Set up logging configuration
logging.basicConfig(
    filename='optimization.log',  # Log file name
    level=logging.INFO,  # Log level
    format='%(asctime)s - %(levelname)s - %(message)s'  # Log format
)

def objective(trial):
    # beta = trial.suggest_loguniform('beta', 1e-10, 1e10)
    # activate_energy_time = trial.suggest_int('activate_energy_time', 0, 1000)
    # guidance_weight = trial.suggest_float('guidance_weight', 0, 1)
    activate_energy_time = trial.suggest_int('activate_energy_time', 0, 300)
    guidance_weight = trial.suggest_float('guidance_weight', 0, 0.5)
    tradeoff_coeff=tradeoff_coeff = 1
    clash_loss_coeff = 1
    # tradeoff_coeff = trial.suggest_float('tradeoff_coeff', 0, 1) # -> fix this for now, when we get rid of distance penalty
    # clash_loss_coeff = trial.suggest_int('clash_loss_coeff', 1, 10000)
    
    # Log the hyperparameters used in the current trial
    # logging.info(f'Running Van Der Waals trial with activate_energy_time: {activate_energy_time}, guidance_weight: {guidance_weight} tradeoff_coeff: {tradeoff_coeff}, clash_loss_coeff: {clash_loss_coeff}')
    logging.info(f'Running UFF trial with activate_energy_time: {activate_energy_time}, guidance_weight: {guidance_weight}')
    
    train_critic_sampler(
        batch_size=32, 
        device='cuda', 
        # beta=beta, 
        beta=0, # placeholder value for now
        guidance_weight=guidance_weight, 
        activate_energy_time=activate_energy_time,
        tradeoff_coeff=tradeoff_coeff,
        clash_loss_coeff=clash_loss_coeff
    ) # --> results saved to file
    
    # optimize for vina score
    avg_vina_score = score_energy_guided_diffusion()
    return avg_vina_score

# study = optuna.create_study(direction='minimize') # lower/more negative vina score is better
# Specify SQLite database for persistent storage
study_name = 'optuna_study'
storage = f'sqlite:///{study_name}.db'
study = optuna.create_study(
    study_name=study_name,
    direction='minimize',
    storage=storage,
    load_if_exists=True
)

n_trials = 100
save_interval = 3  # Save plots and log best params every 10 trials

for i in range(n_trials):
    study.optimize(objective, n_trials=1)  # Run one trial at a time
    
    # Dynamically generate and save plots, log best params every `save_interval` trials
    if (i + 1) % save_interval == 0:
        logging.info(f'Completed {i + 1} trials, saving plots and logging best params.')
        
        # Generate and save plots
        history_plot = vis.plot_optimization_history(study)
        importance_plot = vis.plot_param_importances(study)
        parallel_plot = vis.plot_parallel_coordinate(study)
        slice_plot = vis.plot_slice(study)
        contour_plot = vis.plot_contour(study)
        
        history_plot.write_image(f'optimization_history_{i+1}.png')
        importance_plot.write_image(f'param_importances_{i+1}.png')
        parallel_plot.write_image(f'parallel_coordinate_{i+1}.png')
        slice_plot.write_image(f'slice_plot_{i+1}.png')
        contour_plot.write_image(f'contour_plot_{i+1}.png')
        
        # Log best hyperparameters and performance so far
        best_params = study.best_params
        best_value = study.best_value
        logging.info(f'Best hyperparams after {i+1} trials: {best_params}')
        logging.info(f'Best performance after {i+1} trials (Vina score): {best_value}')

# Final logging of the best hyperparameters and performance
best_params = study.best_params
best_value = study.best_value

logging.info(f'Final Best hyperparameters: {best_params}')
logging.info(f'Final Best performance (Vina score): {best_value}')

print('Best hyperparams: ', best_params)
print('Best performance: ', best_value)