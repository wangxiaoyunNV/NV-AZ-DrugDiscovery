import torch


class Adam:
    def __init__(
        self,
        learning_rate=1.0,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        """
        Initialize the Adam optimizer.

        Parameters:
        - learning_rate: The learning rate (float).
        - beta1: The exponential decay rate for the first moment estimates (float).
        - beta2: The exponential decay rate for the second moment estimates (float).
        - epsilon: A small constant for numerical stability (float).
        """
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = {}  # First moment vector
        self.v = {}  # Second moment vector
        self.t = None

    def step(self, params, grads):
        """
        Update parameters using Adam optimization.

        Parameters:
        - params: A dictionary of parameters to be updated.
        - grads: A dictionary of gradients corresponding to the parameters.

        Returns:
        - updated_params: The updated parameters.
        """
        if not self.m:
            # Initialize m and v to zeros for each parameter
            for key in params:
                self.m[key] = torch.zeros_like(params[key])
                self.v[key] = torch.zeros_like(params[key])

        # Increment time step
        updated_params = {}

        for key in params:
            skip_update = torch.all(torch.abs(grads[key]) < 1e-8, dim=(1, 2), keepdims=True)
            skip_update = skip_update.float()
            # Assume that batch_size is not chaning during subsequential calls
            if self.t is None:
                self.t = 1 - skip_update
            else:
                self.t += 1 - skip_update

            t = self.t.view( [-1] + [1]*(len(self.m[key].shape)-1))

            # Update biased first and second moment estimates
            m_update = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            v_update = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key]**2

            self.m[key] = (1 - skip_update) * m_update + skip_update * self.m[key]
            self.v[key] = (1 - skip_update) * v_update + skip_update * self.v[key]

            # Correct bias in the first and second moment
            m_hat = self.m[key] / (1 - self.beta1**t)
            v_hat = self.v[key] / (1 - self.beta2**t)

            # Update parameters
            u = params[key] - self.learning_rate * m_hat / (v_hat**0.5 + self.epsilon)
            updated_params[key] = (1 - skip_update) * u + skip_update * params[key]

        return updated_params
