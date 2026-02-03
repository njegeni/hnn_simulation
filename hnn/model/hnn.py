import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.integrate import solve_ivp as scipy_solve_ivp
import matplotlib.pyplot as plt

torch.manual_seed(0)
device = torch.device("cpu")

class HNN(nn.Module):
    # nn layers
    def __init__(self, system_dim, hidden_features):
        super().__init__()
        self.layers = nn.ModuleList()
        in_features = 2 * system_dim
        for out_features in hidden_features:
            self.layers.append(nn.Linear(in_features, out_features))
            in_features = out_features
        self.layers.append(nn.Linear(in_features, 1))

    # forward pass
    def forward(self, q, p):
        if q.ndim == 1:
            q = q.unsqueeze(0)
        if p.ndim == 1:
            p = p.unsqueeze(0)

        z = torch.cat([q, p], dim=-1)
        for layer in self.layers[:-1]:
            # Swapped Tanh for Softplus for smoother higher-order derivatives
            z = F.softplus(layer(z))
        h = self.layers[-1](z)
        return h.squeeze(-1)

   # time derivatives using gradient of hamiltonian
    def symplectic_grad(self, q, p):
        q = q.detach().requires_grad_(True)
        p = p.detach().requires_grad_(True)

        h = self.forward(q, p).sum()

        qdot, pdot = torch.autograd.grad(
            h, (p, q), create_graph=True
        )
        
        pdot = -pdot
        return qdot, pdot

    # integrating to simulate trajectories by numerically solving
    def solve_ivp(self, q_0, p_0, t_span, *args, **kwargs):
        def f(t, z):
            z = torch.tensor(z, dtype=torch.float32)
            q, p = torch.split(z, z.shape[-1] // 2, dim=-1)
            qdot, pdot = self.symplectic_grad(q, p)
            return torch.cat([qdot, pdot]).detach().numpy()

        q_0 = torch.atleast_1d(q_0)
        p_0 = torch.atleast_1d(p_0)
        z_0 = torch.cat([q_0, p_0]).detach().numpy()

        sol = scipy_solve_ivp(f, t_span, z_0, *args, **kwargs)
        t = sol.t
        z = sol.y.T
        q, p = np.split(z, 2, axis=-1)

        return t, q, p

# Physics constants
l = 1.0
m = 1.0
g = 9.81
omega = torch.sqrt(torch.tensor(g / l))

def pendulums(t, q_0, dotq_0):
    q = q_0 * torch.cos(omega * t) + (dotq_0 / omega) * torch.sin(omega * t)
    qdot = -q_0 * omega * torch.sin(omega * t) + dotq_0 * torch.cos(omega * t)
    p = m * l**2 * qdot
    pdot = -m * g * l * q
    return q, p, qdot, pdot

pendulums_vmap = torch.vmap(pendulums, in_dims=(0, None, None))

#simulate simple pendulum
def simulate_experiment(ntrajectories, npoints, duration, seed=0):
    torch.manual_seed(seed)
    t = torch.linspace(0, duration, npoints)
    dt = (t[1] - t[0]).item()
    q_0 = torch.rand(ntrajectories, 1) - 0.5
    dotq_0 = torch.zeros(ntrajectories, 1)
    q = torch.empty(ntrajectories, npoints, 1)
    p = torch.empty_like(q)
    qdot = torch.empty_like(q)
    pdot = torch.empty_like(q)

    for i in range(ntrajectories):
        qi, pi, qdi, pdi = pendulums_vmap(t, q_0[i], dotq_0[i])
        q[i], p[i], qdot[i], pdot[i] = qi, pi, qdi, pdi

    #q = q
    qdot = torch.gradient(q, spacing=(dt,), dim=1)[0]
    p = m * l**2 * qdot
    pdot = torch.gradient(p, spacing=(dt,), dim=1)[0]

    return t, (q, p), (qdot, pdot)

def loss_fn(model, batch):
    (q, p), (qdot_true, pdot_true) = batch
    qdot_pred, pdot_pred = model.symplectic_grad(q, p)
    return ((qdot_pred - qdot_true) ** 2 +
            (pdot_pred - pdot_true) ** 2).mean()

def batch_iterator(z, zdot, batch_size, shuffle=True):
    q = z[0].reshape(-1, z[0].shape[-1])
    p = z[1].reshape(-1, z[1].shape[-1])
    qdot = zdot[0].reshape(-1, zdot[0].shape[-1])
    pdot = zdot[1].reshape(-1, zdot[1].shape[-1])
    n = q.shape[0]
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        j = idx[i:i + batch_size]
        yield (q[j], p[j]), (qdot[j], pdot[j])

def train(model, optimizer, z_train, zdot_train, z_test, zdot_test, epochs, batch_size=32):
    history = {"train_loss": [], "test_loss": []}
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch in batch_iterator(z_train, zdot_train, batch_size, True):
            loss = loss_fn(model, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        test_losses = [loss_fn(model, batch).item() for batch in batch_iterator(z_test, zdot_test, batch_size, False)]

        history["train_loss"].append(np.mean(train_losses))
        history["test_loss"].append(np.mean(test_losses))
        
        if (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} | train_loss = {history['train_loss'][-1]:.6f}")
    return history


t_train, z_train, zdot_train = simulate_experiment(10, 100, 10, seed=0)
t_test, z_test, zdot_test = simulate_experiment(10, 100, 10, seed=1)

model = HNN(system_dim=1, hidden_features=[64, 64])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

history = train(model, optimizer, z_train, zdot_train, z_test, zdot_test, epochs=200, batch_size=128)

# Simulation
q_0 = np.array([0.4])
p_0 = np.array([0.0])
duration = 10.0
t_eval = np.linspace(0, duration, 500)

t, qpred, ppred = model.solve_ivp(torch.tensor(q_0, dtype=torch.float32), 
                                 torch.tensor(p_0, dtype=torch.float32), 
                                 (0, duration), t_eval=t_eval)

qtrue, ptrue, _, _ = pendulums(torch.tensor(t), torch.tensor(q_0), torch.tensor(p_0))

#plotting
def plot_results(model, qpred, ppred, qtrue, ptrue):
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    
    # Training History
    ax[0].plot(history['train_loss'], label='Train')
    ax[0].plot(history['test_loss'], label='Test')
    ax[0].set_title('Training History')
    ax[0].set_yscale('log')

    
    # Phase Space 
    ax[1].plot(qtrue, ptrue, 'k--', label='Ground Truth', alpha=0.8, linewidth=2)
    ax[1].plot(qpred, ppred, 'r-', label='HNN Prediction', linewidth=2)
    ax[1].set_title('Phase Space (q vs p)')
    ax[1].set_xlabel('Angle (q)')
    ax[1].set_ylabel('Momentum (p)')

    
    plt.tight_layout()
    plt.show()

plot_results(model, qpred, ppred, qtrue.numpy(), ptrue.numpy())