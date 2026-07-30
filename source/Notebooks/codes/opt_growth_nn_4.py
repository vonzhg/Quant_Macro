# Solve optimal growth model with constrained policy network

import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from tqdm.auto import tqdm


class PolicyNetwork(nn.Module):
    """Neural network with constrained output range"""

    def __init__(self, alpha, c_eps, n1=20, n2=50):
        super().__init__()
        self.alpha = alpha
        self.c_eps = c_eps
        self.net = nn.Sequential(
            nn.Linear(1, n1),
            nn.ReLU(),
            nn.Linear(n1, n2),
            nn.ReLU(),
            nn.Linear(n2, 1),
            nn.Sigmoid()  # Output between 0 and 1
        )

    def forward(self, k0):
        # Scale sigmoid output to [0, k0^alpha - c_eps]
        raw_output = self.net(k0)
        max_capital = torch.clamp(k0 ** self.alpha - self.c_eps, min=1e-9)
        return raw_output * max_capital


class OptimalGrowthSolver:
    def __init__(self, params):
        # Load parameters from dictionary
        self.alpha = params['alpha']
        self.beta = params['beta']
        self.delta = params['delta']
        self.c_eps = params['c_eps']
        self.k_min = params['k_min']
        self.k_max = params['k_max']
        self.n_episode = params['n_episode']
        self.n_epoch = params['n_epoch']
        self.lr = params['lr']
        self.device = params.get('device',
                                 torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))

        # Initialize constrained network
        self.decision_rule = PolicyNetwork(
            alpha=self.alpha,
            c_eps=self.c_eps,
            n1=params['n1'],
            n2=params['n2']
        ).to(self.device)

        # Optimization setup
        self.optimizer = torch.optim.Adam(self.decision_rule.parameters(), lr=self.lr)
        self.loss_fn = nn.MSELoss()
        self.losses = []

        # Capital grid for evaluation
        self.k_vec = torch.linspace(self.k_min, self.k_max, self.n_episode,
                                    device=self.device).view(-1, 1)

    def simulate(self, k0):
        """Simulate capital path with numerical safeguards"""
        k0 = k0.to(self.device)

        # Get constrained capital decision
        k1 = self.decision_rule(k0)

        # Calculate consumption with clamping
        c0 = torch.clamp(k0 ** self.alpha - k1, min=self.c_eps)

        # Next period decisions
        k2 = self.decision_rule(k1)
        c1 = torch.clamp(k1 ** self.alpha - k2, min=self.c_eps)

        # Calculate marginal product with numerical stability
        r1 = self.alpha * torch.clamp(k1, min=1e-6) ** (self.alpha - 1)

        # Euler equation with protected division
        denominator = c0 * r1 * self.beta * self.delta + 1e-9
        ee_errors = (c1 / denominator) - 1

        return k1, ee_errors

    def train(self):
        """Training loop with enhanced numerical stability"""
        start_time = datetime.now()
        print(f"Training started on {self.device}")

        # Initialize progress bar
        pbar = tqdm(total=self.n_epoch, desc="Training Progress", unit="epoch")

        for epoch in range(self.n_epoch):
            self.optimizer.zero_grad()

            # Generate initial capital with lower bound
            k0 = torch.clamp(
                (self.k_max - self.k_min) * torch.rand(self.n_episode, 1, device=self.device) + self.k_min,
                min=1e-6
            )

            # Forward pass
            _, ee_errors = self.simulate(k0)

            # Calculate loss with gradient clipping
            loss = self.loss_fn(ee_errors, torch.zeros_like(ee_errors))
            loss.backward()

            # Prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.decision_rule.parameters(), 1.0)
            self.optimizer.step()

            # Store loss and update progress bar
            self.losses.append(loss.item())
            pbar.set_postfix({'Loss': f"{loss.item():.4e}"})
            pbar.update(1)

        pbar.close()
        print(f"\nTraining completed in {datetime.now() - start_time}")

    def plot_results(self):
        """Visualize results with styled plots"""
        with torch.no_grad():
            # Neural network predictions
            k_pred = self.decision_rule(self.k_vec).cpu().numpy()
            k_analytical = self.alpha * self.delta * self.k_vec.cpu().numpy() ** self.alpha

            # Create styled figure
            plt.figure(figsize=(12, 8))

            # Policy function plot with different styles
            plt.subplot(2, 1, 1)
            plt.plot(self.k_vec.cpu(), k_pred,
                     linestyle='-', linewidth=2, color='blue',
                     alpha=0.8, label='NN Policy')
            plt.plot(self.k_vec.cpu(), k_analytical,
                     linestyle='--', linewidth=2, color='red',
                     alpha=0.8, label='Analytical Policy')
            plt.xlabel('Capital', fontsize=12)
            plt.ylabel('Policy Function', fontsize=12)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)

            # Loss plot with logarithmic scale
            plt.subplot(2, 1, 2)
            plt.semilogy(self.losses, color='green', alpha=0.7)
            plt.xlabel('Epoch', fontsize=12)
            plt.ylabel('Loss (log scale)', fontsize=12)
            plt.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig('optimal_growth_results.png', dpi=300)
            plt.show()


def load_parameters(file_path='parameters.json'):
    """Load parameters from JSON file with validation"""
    with open(file_path, 'r') as f:
        params = json.load(f)

    # Ensure critical parameters are positive
    for key in ['k_min', 'c_eps', 'lr']:
        if params[key] <= 0:
            raise ValueError(f"{key} must be positive")

    return params


def main():
    # Load parameters from JSON
    params = load_parameters()

    # Add device to parameters
    params['device'] = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Initialize solver and train
    solver = OptimalGrowthSolver(params)
    solver.train()
    solver.plot_results()


if __name__ == "__main__":
    main()