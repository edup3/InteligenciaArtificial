"""
Reconocimiento de dígitos MNIST usando Reinforcement Learning (REINFORCE / Policy Gradient)
=============================================================================================

Idea general:
-------------
En lugar de entrenar un clasificador supervisado clásico (cross-entropy directa),
tratamos el problema como un MDP de un solo paso (bandit contextual):

    - Estado (s):  la imagen del dígito (28x28)
    - Acción (a):  el dígito predicho (0-9)
    - Recompensa (r): +1 si la acción coincide con la etiqueta real, -1 si no
    - Política π(a|s): red neuronal (CNN) que da una distribución de probabilidad
      sobre las 10 acciones posibles

El agente (la red) se entrena para maximizar la recompensa esperada usando el
algoritmo REINFORCE:

    ∇J(θ) = E[ (R - b) * ∇θ log π(a|s) ]

donde 'b' es una línea base (baseline) usada para reducir la varianza del
gradiente (aquí usamos el promedio móvil de la recompensa).

Requisitos:
-----------
    pip install torch torchvision --break-system-packages

Uso:
----
    python rl_mnist.py --epochs 5 --batch-size 128
"""

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# --------------------------------------------------------------------------------------
# 1. Red de política (Policy Network)
# --------------------------------------------------------------------------------------
class PolicyNet(nn.Module):
    """
    CNN simple que recibe una imagen 1x28x28 y devuelve una distribución de
    probabilidad sobre 10 acciones (dígitos 0-9). Esta red ES la política π(a|s).
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)   # 28x28 -> 28x28
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)  # 14x14 -> 14x14
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)          # 28x28 -> 14x14
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)          # 14x14 -> 7x7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)
        return F.softmax(logits, dim=-1)  # distribución de probabilidad por acción


# --------------------------------------------------------------------------------------
# 2. Utilidades de datos
# --------------------------------------------------------------------------------------
def get_dataloaders(batch_size: int):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2)
    return train_loader, test_loader


# --------------------------------------------------------------------------------------
# 3. Entrenamiento con REINFORCE
# --------------------------------------------------------------------------------------
def train(policy, train_loader, optimizer, device, epochs, reward_correct=1.0, reward_wrong=-1.0):
    """
    Bucle de entrenamiento por policy gradient (REINFORCE) con baseline
    de promedio móvil para reducir varianza.
    """
    baseline = 0.0
    baseline_momentum = 0.95  # qué tanto peso le damos a la historia del baseline

    policy.train()
    step = 0

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        running_reward = 0.0
        running_loss = 0.0
        n_batches = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # 1) La política observa el estado (imagen) y produce una distribución
            probs = policy(images)                 # (batch, 10)
            dist = Categorical(probs)

            # 2) El agente MUESTREA una acción (dígito predicho) de esa distribución
            #    (muestrear, no argmax, es clave para poder explorar en RL)
            actions = dist.sample()                 # (batch,)

            # 3) Recompensa: +1 si acierta, -1 si falla
            rewards = torch.where(
                actions == labels,
                torch.tensor(reward_correct, device=device),
                torch.tensor(reward_wrong, device=device),
            ).float()

            # 4) Actualizamos el baseline (promedio móvil de la recompensa)
            batch_mean_reward = rewards.mean().item()
            baseline = baseline_momentum * baseline + (1 - baseline_momentum) * batch_mean_reward

            # 5) Ventaja = recompensa - baseline (reduce varianza del gradiente)
            advantage = rewards - baseline

            # 6) Pérdida REINFORCE: -log π(a|s) * ventaja
            log_probs = dist.log_prob(actions)
            loss = -(log_probs * advantage).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_reward += batch_mean_reward
            running_loss += loss.item()
            n_batches += 1
            step += 1

        avg_reward = running_reward / n_batches
        avg_loss = running_loss / n_batches
        elapsed = time.time() - epoch_start
        print(f"[Epoch {epoch}/{epochs}] "
              f"recompensa_promedio={avg_reward:+.3f}  "
              f"loss={avg_loss:.4f}  "
              f"baseline={baseline:+.3f}  "
              f"({elapsed:.1f}s)")


# --------------------------------------------------------------------------------------
# 4. Evaluación (accuracy real, usando argmax = política determinista)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(policy, test_loader, device):
    policy.eval()
    correct = 0
    total = 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        probs = policy(images)
        preds = probs.argmax(dim=-1)  # en evaluación usamos la acción más probable
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    accuracy = correct / total
    print(f"Precisión en test: {accuracy * 100:.2f}%  ({correct}/{total})")
    return accuracy


# --------------------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="RL (REINFORCE) para reconocimiento MNIST")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-path", type=str, default="rl_mnist_policy.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    train_loader, test_loader = get_dataloaders(args.batch_size)

    policy = PolicyNet().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    print("\n=== Precisión antes de entrenar (política aleatoria) ===")
    evaluate(policy, test_loader, device)

    print("\n=== Entrenando con REINFORCE ===")
    train(policy, train_loader, optimizer, device, args.epochs)

    print("\n=== Precisión final ===")
    evaluate(policy, test_loader, device)

    torch.save(policy.state_dict(), args.save_path)
    print(f"\nModelo guardado en: {args.save_path}")


if __name__ == "__main__":
    main()
