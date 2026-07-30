import json
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from tqdm.auto import tqdm

# -----------------------------------------------------------
# 1. Neural Networks: ValueNet and PolicyNet
# -----------------------------------------------------------
class ValueNet(nn.Module):
    """
    Approximates the value function V(k).
    Input: capital k (shape [batch_size, 1])
    Output: scalar value V(k) (shape [batch_size, 1])
    """
    def __init__(self, n_hidden1=64, n_hidden2=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, n_hidden1),
            nn.ReLU(),
            nn.Linear(n_hidden1, n_hidden2),
            nn.ReLU(),
            nn.Linear(n_hidden2, 1)
        )

    def forward(self, k):
        return self.net(k)

class PolicyNet(nn.Module):
    """
    Approximates the policy function g(k) = next-period capital.
    Input: capital k (shape [batch_size, 1])
    Output: next-period capital k' (shape [batch_size, 1])
    """
    def __init__(self, alpha, c_eps, n_hidden1=64, n_hidden2=64):
        super().__init__()
        self.alpha = alpha
        self.c_eps = c_eps
        self.net = nn.Sequential(
            nn.Linear(1, n_hidden1),
            nn.ReLU(),
            nn.Linear(n_hidden1, n_hidden2),
            nn.ReLU(),
            nn.Linear(n_hidden2, 1),
            nn.Sigmoid()  # ensures output in (0,1)
        )

    def forward(self, k):
        # Production function: f(k) = k^alpha
        # feasible max next capital = f(k) - c_eps
        # So we scale sigmoid's (0,1) output to [0, f(k)-c_eps]
        with torch.no_grad():
            max_kp = torch.clamp(k**self.alpha - self.c_eps, min=1e-9)
        # Let raw_output in (0,1), then scale to [0, max_kp]
        raw_output = self.net(k)
        return raw_output * max_kp


# -----------------------------------------------------------
# 2. Solver class: We do alternating updates of Value and Policy
# -----------------------------------------------------------
class OptimalGrowthTwoNetSolver:
    def __init__(self, params):
        # Model parameters
        self.alpha = params["alpha"]
        self.beta  = params["beta"]
        self.c_eps = params["c_eps"]
        self.k_min = params["k_min"]
        self.k_max = params["k_max"]
        self.n_epoch = params["n_epoch"]        # total number of outer loops
        self.n_inner_value = params.get("n_inner_value", 1)   # # of value net updates per iteration
        self.n_inner_policy = params.get("n_inner_policy", 1) # # of policy net updates per iteration
        self.n_batch = params.get("n_batch", 200) # batch size of states

        self.lr_value = params["lr_value"] if "lr_value" in params else 1e-3
        self.lr_policy = params["lr_policy"] if "lr_policy" in params else 1e-3

        self.device = params.get("device", torch.device("cpu"))

        # Initialize networks
        self.value_net = ValueNet(
            n_hidden1=params["n1"],
            n_hidden2=params["n2"]
        ).to(self.device)

        self.policy_net = PolicyNet(
            alpha=self.alpha,
            c_eps=self.c_eps,
            n_hidden1=params["n1"],
            n_hidden2=params["n2"]
        ).to(self.device)

        # Optimizers
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(), lr=self.lr_value)
        self.policy_optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.lr_policy)

        # Loss trackers
        self.value_losses = []
        self.policy_objectives = []

        # Create a grid for evaluation
        self.k_grid_eval = torch.linspace(self.k_min, self.k_max, 100, device=self.device).view(-1, 1)

    # -----------------------------------------------------
    # 2.1. Utility function
    # -----------------------------------------------------
    def utility(self, k0, kp):
        """
        Simple log utility: u = log(c), c = k0^alpha - kp, clamped at c_eps.
        """
        c = torch.clamp(k0**self.alpha - kp, min=self.c_eps)
        return torch.log(c)

    # -----------------------------------------------------
    # 2.2. Value function update (Policy Evaluation)
    # -----------------------------------------------------
    def value_update_step(self):
        """
        Given current policy_net, we do one gradient step on the value_net
        to minimize the Bellman error:
          L = mean( (V(k) - [u(k, g(k)) + beta V(g(k))])^2 )
        """
        self.value_optimizer.zero_grad()

        # Sample batch of capital states
        k_batch = torch.rand(self.n_batch, 1, device=self.device)*(self.k_max-self.k_min) + self.k_min

        # Current estimate: V(k)
        v_current = self.value_net(k_batch)

        # Next capital according to current policy
        kp_batch = self.policy_net(k_batch)

        # Bellman RHS: u + beta*V(k')
        u_batch = self.utility(k_batch, kp_batch)
        v_next = self.value_net(kp_batch).detach()  # detach so we don't backprop through V(k') here
        bellman_rhs = u_batch + self.beta * v_next

        # MSE loss
        loss = nn.functional.mse_loss(v_current, bellman_rhs)
        loss.backward()
        self.value_optimizer.step()

        return loss.item()

    # -----------------------------------------------------
    # 2.3. Policy function update (Policy Improvement)
    # -----------------------------------------------------
    def policy_update_step(self):
        """
        Given current value_net, we update policy_net by maximizing
          E[ u(k, g(k)) + beta V(g(k)) ].
        We do a gradient ascent, but in PyTorch we do gradient descent on negative objective.
        """
        self.policy_optimizer.zero_grad()

        # Sample batch of capital states
        k_batch = torch.rand(self.n_batch, 1, device=self.device)*(self.k_max-self.k_min) + self.k_min

        # Proposed next capital
        kp_batch = self.policy_net(k_batch)
        # Evaluate the objective
        u_batch = self.utility(k_batch, kp_batch)
        v_next = self.value_net(kp_batch)

        # Mean objective
        objective = torch.mean(u_batch + self.beta * v_next)

        # We want to maximize -> so we minimize -objective
        loss = -objective
        loss.backward()
        self.policy_optimizer.step()

        # Return the positive objective for logging
        return objective.item()

    # -----------------------------------------------------
    # 2.4. Main training loop: Alternate between updates
    # -----------------------------------------------------
    def train(self):
        print(f"Training started on device={self.device}")
        pbar = tqdm(range(self.n_epoch), desc="Outer Loop")

        for _ in pbar:
            # Value net update
            for _ in range(self.n_inner_value):
                v_loss = self.value_update_step()
            self.value_losses.append(v_loss)

            # Policy net update
            for _ in range(self.n_inner_policy):
                policy_obj = self.policy_update_step()
            self.policy_objectives.append(policy_obj)

            pbar.set_postfix({
                "ValueLoss": f"{v_loss:.4e}",
                "PolicyObj": f"{policy_obj:.4e}"
            })

    # -----------------------------------------------------
    # 2.5. Plot the results
    # -----------------------------------------------------
    def plot_results(self):
        with torch.no_grad():
            # Evaluate the value function
            V_eval = self.value_net(self.k_grid_eval).cpu().numpy()
            # Evaluate the policy function
            g_eval = self.policy_net(self.k_grid_eval).cpu().numpy()

        # Plot Value Function
        plt.figure(figsize=(12,5))
        plt.subplot(1,2,1)
        plt.plot(self.k_grid_eval.cpu().numpy(), V_eval, label="V(k)")
        plt.xlabel("Capital, k")
        plt.ylabel("Value Function")
        plt.grid(True, alpha=0.3)
        plt.legend()

        # Plot Policy Function
        plt.subplot(1,2,2)
        plt.plot(self.k_grid_eval.cpu().numpy(), g_eval, label="g(k)", color="green")
        plt.xlabel("Capital, k")
        plt.ylabel("Policy Function k'")
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.tight_layout()
        plt.show()

        # Plot learning curves
        plt.figure(figsize=(10,4))
        plt.subplot(1,2,1)
        plt.semilogy(self.value_losses, label="Value Loss (log scale)")
        plt.xlabel("Iteration")
        plt.ylabel("MSE")
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.subplot(1,2,2)
        plt.plot(self.policy_objectives, label="Policy Objective")
        plt.xlabel("Iteration")
        plt.ylabel("E[u + beta * V]")
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.tight_layout()
        plt.show()


# -----------------------------------------------------------
# 3. Example parameter-loading
# -----------------------------------------------------------
def load_parameters(file_path='parameters.json'):
    with open(file_path, 'r') as f:
        params = json.load(f)
    return params

# -----------------------------------------------------------
# 4. Main function
# -----------------------------------------------------------
def main():
    # Example: read parameters from JSON or define them inline
    # (Here we assume the JSON has the same structure as before)
    params = load_parameters()

    # You can add new parameters for the second net or unify them:
    # e.g., "n1", "n2", "n_epoch", etc.
    params['device'] = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Separate learning rates if desired
    params['lr_value'] = params['lr']  # Can use different rates if needed
    params['lr_policy'] = params['lr']

    # Number of outer iterations (high-level loops)
    n_iterations = params.get("n_iterations", 50)

    # Number of updates per iteration
    n_inner_value = params.get("n_inner_value", 10)  # Value function updates per iteration
    n_inner_policy = params.get("n_inner_policy", 5)  # Policy function updates per iteration

    # Initialize solver
    solver = OptimalGrowthTwoNetSolver(params)

    print("\nTraining started...\n")

    for iteration in range(n_iterations):
        print(f"Iteration {iteration + 1}/{n_iterations}")

        # Step 1: Update Value Function multiple times
        for _ in range(n_inner_value):
            value_loss = solver.value_update_step()

        # Step 2: Update Policy Function multiple times
        for _ in range(n_inner_policy):
            policy_objective = solver.policy_update_step()

        # Print progress
        print(f"  Value Loss: {value_loss:.4e},  Policy Objective: {policy_objective:.4e}")

    print("\nTraining completed.\n")

    # Plot results
    solver.plot_results()


if __name__ == "__main__":
    main()
