import numpy as np
import torch
from torch import nn
from scipy.integrate import solve_ivp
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
            z = torch.tanh(layer(z))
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

        sol = solve_ivp(f, t_span, z_0, *args, **kwargs)
        t = sol.t
        z = sol.y.T
        q, p = np.split(z, 2, axis=-1)

        return t, q, p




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

pendulums = torch.vmap(pendulums, in_dims=(0, None, None))

def simulate_experiment(ntrajectories, npoints, duration, noise_std=0.01, seed=0):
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
        qi, pi, qdi, pdi = pendulums(t, q_0[i], dotq_0[i])
        q[i], p[i], qdot[i], pdot[i] = qi, pi, qdi, pdi

    q = q + noise_std * torch.randn_like(q)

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

def train_step(model, optimizer, batch):
    model.train()
    loss = loss_fn(model, batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def eval_step(model, batch):
    model.eval()
    loss = loss_fn(model, batch)
    return loss.item()

def train(
    model,
    optimizer,
    z_train,
    zdot_train,
    z_test,
    zdot_test,
    epochs,
    batch_size=32
):
    history = {"train_loss": [], "test_loss": []}

    for epoch in range(epochs):
        train_losses = [
            train_step(model, optimizer, batch)
            for batch in batch_iterator(z_train, zdot_train, batch_size, True)
        ]

        test_losses = [
            eval_step(model, batch)
            for batch in batch_iterator(z_test, zdot_test, batch_size, False)
        ]

        history["train_loss"].append(np.mean(train_losses))
        history["test_loss"].append(np.mean(test_losses))

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"train_loss = {history['train_loss'][-1]:.6f} | "
            f"test_loss = {history['test_loss'][-1]:.6f}"
        )

    return history

t_train, z_train, zdot_train = simulate_experiment(10, 100, 10, seed=0)
t_test, z_test, zdot_test = simulate_experiment(10, 100, 10, seed=1)

model = HNN(system_dim=1, hidden_features=[64, 64])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

history = train(
    model,
    optimizer,
    z_train,
    zdot_train,
    z_test,
    zdot_test,
    epochs=200,
    batch_size=128
)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(history['train_loss'], label='Train')
ax.plot(history['test_loss'], label='Test')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.legend()
ax.set_title('Training history')

plt.show()

q_0 = np.random.uniform(-0.5, 0.5, (1,))
dotq_0 = p_0 = np.zeros((1,))
duration = 10.0
dt = 0.01
t = np.arange(0, duration, dt)

print("Starting solve_ivp...")
q_0_torch = torch.tensor(q_0, dtype=torch.float32)
p_0_torch = torch.tensor(p_0, dtype=torch.float32)
t, qpred, ppred = model.solve_ivp(q_0_torch, p_0_torch, (0, duration), t_eval=t, method='RK45', max_step=0.1)
print("Finished solve_ivp")

qtrue, ptrue, _, _ = pendulums(torch.tensor(t), torch.tensor(q_0), torch.tensor(dotq_0))

qpred_torch = torch.tensor(qpred, dtype=torch.float32)
ppred_torch = torch.tensor(ppred, dtype=torch.float32)
qtrue_torch = torch.tensor(qtrue.numpy(), dtype=torch.float32)
ptrue_torch = torch.tensor(ptrue.numpy(), dtype=torch.float32)

energypred_trajectorypred = model(qpred_torch, ppred_torch).detach().numpy()
energypred_trajectorytrue = model(qtrue_torch, ptrue_torch).detach().numpy()
energytrue_trajectorypred = (ppred**2 / (2 * m * l**2) + 0.5 * m * g * l * qpred**2).squeeze()
energytrue_trajectorytrue = (ptrue.numpy()**2 / (2 * m * l**2) + 0.5 * m * g * l * qtrue.numpy()**2).squeeze()

fig, ax = plt.subplots(figsize=(9, 4))
results = {
    r'$H_{\mathbf{\theta}}(q_{\text{pred}}, p_{\text{pred}})$': energypred_trajectorypred,
    r'$H_{\mathbf{\theta}}(q_{\text{true}}, p_{\text{true}})$': energypred_trajectorytrue,
    r'$H(q_{\text{pred}}, p_{\text{pred}})$': energytrue_trajectorypred,
    r'$H(q_{\text{true}}, p_{\text{true}})$': energytrue_trajectorytrue
}
for label, energy in results.items():
    ax.plot(t, energy, label=label)
ax.set_xlabel(r'Time ($\mathrm{s}$)')
ax.set_ylabel(r'Energy ($\mathrm{J}$)')
ax.legend()
plt.show()

