import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from tqdm.auto import tqdm


# -----------------------------------------------------------
# 1. Generic Neural Network Block
# -----------------------------------------------------------
class MLP(nn.Module):
    """
    A simple Multi-Layer Perceptron.
    - 'output_activation': Optional activation for the final layer.
    """

    def __init__(self, input_dim=1, hidden_dim=128, output_dim=1, output_activation=None):
        super().__init__()
        layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        ]
        if output_activation:
            layers.append(output_activation)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# -----------------------------------------------------------
# 2. The Main Solver Class
# -----------------------------------------------------------
class OptimalGrowthSolver:
    def __init__(self, config):
        """
        Initializes the solver with economic parameters and training settings.
        """
        self.alpha = config.get("alpha", 0.34)
        self.beta = config.get("beta", 0.9)
        self.device = config.get("device", torch.device("cpu"))

        # Training Hyperparameters
        self.batch_size = config.get("batch_size", 128)
        self.T_sim = config.get("T_sim", 50)
        self.lr = config.get("lr", 1e-3)

        # Soft Constraint Parameters
        self.c_epsilon = 1e-4
        self.penalty_factor = 1000.0

        # Stochastic Shocks (Log-Normal)
        self.shock_mean = 0.0
        self.shock_std = 0.1

        # Initialize State Space Bounds
        self._init_bounds()

        # Initialize Networks
        # Value Net: Approximates V(y) -> scalar
        self.value_net = MLP(output_activation=None).to(self.device)

        # Policy Net: Approximates k'(y) -> scalar
        # We use Softplus to ensure the raw network output is strictly positive
        self.policy_net = MLP(output_activation=nn.Softplus()).to(self.device)

        # Optimizers
        self.opt_val = torch.optim.Adam(self.value_net.parameters(), lr=self.lr)
        self.opt_pol = torch.optim.Adam(self.policy_net.parameters(), lr=self.lr)

    def _init_bounds(self):
        """
        Calculates steady state capital and sets the upper bound for sampling.
        k_ss = (alpha * beta)^(1 / (1 - alpha))
        """
        # Analytical Steady State for k
        self.k_ss = (self.alpha * self.beta) ** (1 / (1 - self.alpha))

        # Analytical Steady State for y (Output)
        # Assuming mean shock E[z] approx 1 for bounds calculation
        self.y_ss = self.k_ss ** self.alpha

        # Upper bound as requested: 1.5 * k_ss
        k_max = 1.5 * self.k_ss

        # Convert k_max to corresponding y_max (wealth)
        # This ensures our state space covers the relevant range
        self.y_max = k_max ** self.alpha
        self.y_min = 0.01

        print(f"--- Model Initialized ---")
        print(f"Steady State k*: {self.k_ss:.4f}")
        print(f"Steady State y*: {self.y_ss:.4f}")
        print(f"Training Bounds (y): [{self.y_min}, {self.y_max:.4f}]")

    def get_shocks(self, shape):
        """Generates log-normal productivity shocks."""
        eps = torch.randn(shape, device=self.device)
        return torch.exp(self.shock_mean + self.shock_std * eps)

    def penalized_utility(self, c_raw):
        """
        Computes log(c) with a soft penalty if c <= 0.
        Logic:
          1. If c <= 0, push it to epsilon for log calc.
          2. Add linear penalty proportional to violation distance.
        """
        # Safe consumption for log calculation
        c_safe = torch.clamp(c_raw, min=self.c_epsilon)
        u = torch.log(c_safe)

        # Penalty term
        # violation is positive if c_raw < c_epsilon
        violation = torch.relu(self.c_epsilon - c_raw)
        penalty = self.penalty_factor * violation

        return u - penalty

    def simulate_trajectory(self, y_initial):
        """
        Simulates the economy for T_sim periods.
        Returns the discounted sum of utilities (The 'Objective').
        """
        y_curr = y_initial
        cumulative_utility = 0.0
        discount = 1.0

        for _ in range(self.T_sim):
            # 1. Policy Choice: k' = g(y)
            k_prime = self.policy_net(y_curr)

            # 2. Implied Consumption: c = y - k'
            c_raw = y_curr - k_prime

            # 3. Utility with Penalty
            u = self.penalized_utility(c_raw)
            cumulative_utility += discount * u

            # 4. Transition: y' = z * (k')^alpha
            z = self.get_shocks(y_curr.shape)
            y_next = z * (k_prime ** self.alpha)

            # Update
            y_curr = y_next
            discount *= self.beta

        # 5. Bootstrap Terminal Value
        # Add the continuation value V(y_T) estimated by ValueNet
        v_terminal = self.value_net(y_curr)
        total_objective = cumulative_utility + discount * v_terminal

        return total_objective

    def train_step(self):
        # 1. Sample state batch (Wealth y)
        # Uniform sampling within the steady-state defined bounds
        y0 = torch.rand(self.batch_size, 1, device=self.device)
        y0 = y0 * (self.y_max - self.y_min) + self.y_min

        # 2. Compute Simulation Objective (J)
        # This graph tracks gradients back to Policy parameters
        J_objective = self.simulate_trajectory(y0)

        # ----------------------------------------
        # Phase A: Train Policy
        # Objective: Maximize J (or Minimize -J)
        # ----------------------------------------
        self.opt_pol.zero_grad()
        loss_pol = -torch.mean(J_objective)

        # Retain graph because we need J_objective for Phase B (optionally)
        # or simply because we generated J using PolicyNet
        loss_pol.backward(retain_graph=True)
        self.opt_pol.step()

        # ----------------------------------------
        # Phase B: Train Value Function
        # Objective: V(y0) should estimate J(y0)
        # Critical: Detach J so we don't train Policy via Value loss
        # ----------------------------------------
        target_val = J_objective.detach()

        self.opt_val.zero_grad()
        pred_val = self.value_net(y0)
        loss_val = nn.functional.mse_loss(pred_val, target_val)
        loss_val.backward()
        self.opt_val.step()

        return loss_pol.item(), loss_val.item()

    def train(self, epochs=5000):
        print(f"Starting training for {epochs} epochs...")
        pbar = tqdm(range(epochs))
        history = {'reward': [], 'v_loss': []}

        for _ in pbar:
            l_pol, l_val = self.train_step()
            history['reward'].append(-l_pol)
            history['v_loss'].append(l_val)

            if _ % 100 == 0:
                pbar.set_postfix({'Reward': -l_pol, 'V_MSE': l_val})

        return history

    def validate_against_closed_form(self):
        """
        Checks results against the Delta=1.0 (Full Depreciation) closed form solution.
        k* = alpha * beta * y
        """
        # Generate evaluation grid
        y_grid = torch.linspace(self.y_min, self.y_max, 200, device=self.device).unsqueeze(1)

        with torch.no_grad():
            k_pred = self.policy_net(y_grid)
            v_pred = self.value_net(y_grid)

        # Convert to numpy
        y = y_grid.cpu().numpy()
        k = k_pred.cpu().numpy()
        v = v_pred.cpu().numpy()

        # Closed Form (Specific to Log Utility + Full Depreciation)
        k_true = self.alpha * self.beta * y

        # Plotting
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))

        # 1. Policy Function
        ax[0].plot(y, k, 'b-', lw=3, label='Neural Net Policy')
        ax[0].plot(y, k_true, 'r--', lw=2, label=f'Closed Form ($\\alpha\\beta y$)')
        ax[0].set_title("Policy Function Validation")
        ax[0].set_xlabel("Wealth (y)")
        ax[0].set_ylabel("Investment (k')")
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)

        # 2. Savings Rate (Should be constant)
        s_rate_pred = k / y
        s_rate_true = self.alpha * self.beta

        ax[1].plot(y, s_rate_pred, 'g-', lw=2, label='Predicted Savings Rate')
        ax[1].axhline(s_rate_true, color='r', linestyle='--', label=f'True Rate ({s_rate_true:.2f})')
        ax[1].set_ylim(0, 1.0)
        ax[1].set_title("Savings Rate Check ($k'/y$)")
        ax[1].set_xlabel("Wealth (y)")
        ax[1].legend()
        ax[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# -----------------------------------------------------------
# 3. Execution Block
# -----------------------------------------------------------
if __name__ == "__main__":
    # Configuration
    config = {
        "alpha": 0.65,
        "beta": 0.9,  # Requirement: beta = 0.9
        "batch_size": 128,
        "T_sim": 30,  # Requirement: T-period simulation
        "lr": 1e-3,
        "device": torch.device("cuda" if torch.cuda.is_available() else "cpu")
    }

    # Instantiate
    solver = OptimalGrowthSolver(config)

    # Train
    history = solver.train(epochs=3000)

    # Validate
    solver.validate_against_closed_form()