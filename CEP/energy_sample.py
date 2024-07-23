import scipy
from dataset.dataset import *
from matplotlib import pyplot as plt


def energy_sample(env, ss, sample_per_state=1000, **kwargs): # this function samples data based on energy values
    data, e = inf_train_gen(env,batch_size=1000*sample_per_state) # generates data and energy values using inf_train_gen() function defined in dataset.py these are hardcoded to moons and various shapes (unconditioned case). Need to replace this with the LEARNED energies from molecules (conditioned case).
    ori_e = e # stores original energy values
    e = e * ss # scales energy values by ss

    index = np.random.choice(1000*sample_per_state, p=scipy.special.softmax(e).squeeze(), size=sample_per_state, replace=False) # Selects indices based on a softmax probability distribution of the scaled energy values.
    data = data[index] # Retrieves the data corresponding to the selected indices.
    ori_e = ori_e[index] # Retrieves the original energy values corresponding to the selected indices.
    return data, ori_e # Returns the sampled data and the original energy values. NOW WE JUST NEED TO TAKE THE SAMPLED DATA WHICH ARE THE ATOMS THAT ARE MOST IMPORTANT IN THE BINDING POCKET AND FEED THOSE INTO THE COST FUNCTION OF TARGETDIFF.