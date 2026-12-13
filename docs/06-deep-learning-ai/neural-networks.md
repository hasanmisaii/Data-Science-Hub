---
tags:
  - Deep Learning
  - Neural Networks
  - Foundational
  - PyTorch
---

# Neural Networks Cheat Sheet

## 1. The Mental Model: How a Neural Network Learns

At its core, a neural network is a stack of simple mathematical functions that learns to transform raw inputs $x$ into accurate predictions $\hat{y}$ by adjusting internal weights through trial and error.

```text
Inputs (x)          Hidden Layer (Learned Features)       Output (ŷ)
  [ x₁ ] ──(w₁₁)──┐
                  ├──► [ Σ(w·x) + b  ──►  Activation ] ──► [ ŷ ]
  [ x₂ ] ──(w₂₁)──┘
```

### The 4-Step Training Loop
Every neural network—from a 2-layer classifier to a Large Language Model—trains by repeating four steps over batches of data:

1. **Forward Pass:** Multiply inputs by weights $W$, add bias $b$, and pass through a non-linear activation function $\sigma$:
   $$z = Wx + b, \qquad a = \sigma(z)$$
2. **Compute Loss ($\mathcal{L}$):** Measure how far the prediction $\hat{y}$ is from the true label $y$ (a single scalar error score).
3. **Backward Pass (Backpropagation):** Use the calculus **chain rule** to compute how much each weight contributed to the error ($\frac{\partial \mathcal{L}}{\partial W}$).
4. **Optimizer Step (Gradient Descent):** Nudge every weight slightly in the opposite direction of its gradient to reduce future error:
   $$W \leftarrow W - \eta \frac{\partial \mathcal{L}}{\partial W}$$
   *(where $\eta$ is the **learning rate**, controlling step size).*

---

## 2. Activation Functions (Adding Non-Linearity)

Without activation functions, stacking 100 linear layers collapses into a single linear equation ($y = Wx + b$). Activations bend the decision boundary so the network can learn curves, images, and language.

| Activation | Formula | Output Range | Where to Use It | Watch-Outs |
| :--- | :--- | :--- | :--- | :--- |
| **ReLU** | $\max(0, z)$ | $[0, \infty)$ | **Default for hidden layers** in MLPs & CNNs | "Dying ReLU" if gradients push neurons permanently below $0$ |
| **Leaky ReLU** | $\max(0.01z, z)$ | $(-\infty, \infty)$ | Hidden layers when standard ReLU neurons die | Adds a tiny slope for negative values |
| **GELU** | $z \cdot \Phi(z)$ | $(-0.17, \infty)$ | **Transformers & LLMs** (BERT, GPT) | Slightly more compute than ReLU |
| **Sigmoid** | $\frac{1}{1 + e^{-z}}$ | $(0, 1)$ | **Binary classification output layer** (probability) | Vanishing gradients if used in deep hidden layers |
| **Tanh** | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | RNNs, LSTMs, zero-centered hidden states | Saturates for very large positive/negative inputs |
| **Softmax** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | $(0, 1)$, sums to $1$ | **Multiclass output layer** (mutually exclusive classes) | Sensitive to outliers; combine with log-loss for stability |

---

## 3. Loss Functions & Optimizers

### Choosing the Right Loss Function

| Task Type | Output Layer Activation | Loss Function | PyTorch Class |
| :--- | :--- | :--- | :--- |
| **Regression** (continuous $y$) | Linear (none) | Mean Squared Error (MSE) or Huber Loss | `nn.MSELoss()` / `nn.SmoothL1Loss()` |
| **Binary Classification** ($0$ or $1$) | Sigmoid (or raw logits) | Binary Cross-Entropy (BCE) | `nn.BCEWithLogitsLoss()` |
| **Multiclass Classification** ($1$ of $K$) | Softmax (or raw logits) | Categorical Cross-Entropy | `nn.CrossEntropyLoss()` |

### Choosing an Optimizer

| Optimizer | How It Updates Weights | Best Use Case | Typical Starting LR ($\eta$) |
| :--- | :--- | :--- | :--- |
| **SGD + Momentum** | Accumulates velocity in consistent gradient directions | Computer vision (CNNs), when peak generalization matters | `1e-2` to `1e-1` |
| **Adam** | Adapts learning rate per parameter using 1st & 2nd moments | Fast prototyping, tabular MLPs, general deep learning | `1e-3` (Karpathy constant: `3e-4`) |
| **AdamW** | Decouples weight decay ($L_2$ regularization) from adaptive gradients | **Default for Transformers, LLMs, and modern architectures** | `1e-4` to `3e-4` |

---

## 4. Which Architecture Should You Use?

| Data Type | Architecture | Core Building Block | Typical Use Cases |
| :--- | :--- | :--- | :--- |
| **Tabular / Vector Data** | **MLP** (Multilayer Perceptron) | Dense linear layers (`nn.Linear`) | Tabular baselines, embeddings, policy networks *(Note: try XGBoost first on raw tables)* |
| **Images & Spatial Grids** | **CNN** (Convolutional Neural Net) | Sliding spatial filters (`nn.Conv2d`) + Pooling | Object detection, medical imaging, visual inspection |
| **Text, Audio & Sequences** | **Transformer** | Self-Attention (`nn.MultiheadAttention`) | LLMs, translation, summarization, multimodal AI |
| **Time Series & Streaming** | **RNN / LSTM / GRU** or **1D-CNN** | Recurrent hidden state $h_t$ | Low-latency sensor streams, sequential state tracking |
| **Unlabeled Compression** | **Autoencoder / VAE** | Bottleneck Encoder $\rightarrow$ Decoder | Anomaly detection, denoising, latent representation learning |

---

## 5. Regularization & Training Troubleshooting

### How to Prevent Overfitting
* **Weight Decay (`weight_decay=1e-2`):** Penalizes large weights so the network relies on many small features rather than memorizing noise.
* **Dropout (`nn.Dropout(0.2)`):** Randomly zeroes out a percentage of neurons during training so layers cannot co-adapt.
* **Normalization (`BatchNorm1d` / `LayerNorm`):** Keeps layer activations centered around mean $0$ and variance $1$, stabilizing gradients and allowing higher learning rates.
* **Early Stopping:** Monitor validation loss every epoch and stop training once validation loss stops improving for $N$ epochs.

### Fast Diagnostic Guide

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| **Loss is `NaN` or explodes** | Learning rate too high or unscaled input features | Standardize inputs (`StandardScaler`), lower LR by $10\times$, add gradient clipping (`clip_grad_norm_`) |
| **Loss does not decrease at all** | Learning rate too tiny, dead ReLUs, or bug in labels/loss | Overfit a **single batch of 10 samples** first—if loss doesn't hit $\approx 0$, check your code |
| **Train loss low, Val loss high** | Overfitting to training set | Add Dropout, increase `weight_decay`, add data augmentation, or shrink layer widths |
| **Both Train & Val loss high** | Underfitting (model too small or undertrained) | Increase hidden units/layers, train longer, or try `AdamW` with `lr=1e-3` |

---

## 6. Executable Example: Your First PyTorch Neural Network

!!! tip "Run This Example Interactively"
    Test changing `hidden_dim`, switching `nn.ReLU()` to `nn.Tanh()`, or adjusting `lr` directly in [Google Colab](https://colab.research.google.com/) or [JupyterLite](https://jupyter.org/try-jupyter/lab/) (notebook file: `docs/notebooks/neural_networks_pytorch.ipynb`).

```python
import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Create non-linear 2D dataset (two interleaving half-circles)
X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
X_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# 2. Define a 3-layer Neural Network (MLP)
class BinaryClassifier(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Outputs raw logits (BCEWithLogitsLoss applies Sigmoid)
        )

    def forward(self, x):
        return self.net(x)

torch.manual_seed(42)
model = BinaryClassifier()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)

# 3. Training Loop (4 Steps: Forward -> Loss -> Backward -> Step)
for epoch in range(200):
    model.train()
    logits = model(X_train)               # Step 1: Forward pass
    loss = criterion(logits, y_train)     # Step 2: Compute loss

    optimizer.zero_grad()                 # Clear old gradients
    loss.backward()                       # Step 3: Backpropagation
    optimizer.step()                      # Step 4: Update weights

# 4. Evaluate on Unseen Test Data
model.eval()
with torch.no_grad():
    test_probs = torch.sigmoid(model(X_test))
    preds = (test_probs >= 0.5).float()
    accuracy = (preds == y_test).float().mean().item()

print(f"Final Train Loss: {loss.item():.4f} | Test Accuracy: {accuracy:.1%}")
```

---

## References & Further Reading

* **Visual Intuition (Start Here):** Sanderson, G. (3Blue1Brown) — [*But what is a neural network? (Deep Learning Series, Chapters 1–4)*](https://www.3blue1brown.com/topics/neural-networks) — the clearest visual explanation of weights, gradients, and backpropagation.
* **Code-First Course:** Karpathy, A. — [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html) — starts by building backpropagation (`micrograd`) from scratch in ~100 lines of Python before scaling to Transformers.
* **Interactive Textbook:** Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. — [*Dive into Deep Learning (d2l.ai)*](https://d2l.ai/), Chapters 3–5 (Linear Neural Networks & Multilayer Perceptrons).
* **Foundational Textbook:** Goodfellow, I., Bengio, Y., & Courville, A. — [*Deep Learning*](https://www.deeplearningbook.org/) (MIT Press), Chapters 6–8 (Deep Feedforward Networks, Regularization, and Optimization).
* **Practical Debugging Guide:** Karpathy, A. — [*A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/) — essential step-by-step checklist for diagnosing silent training bugs.
* **Official Documentation:** [PyTorch Learn the Basics Tutorial](https://pytorch.org/tutorials/beginner/basics/intro.html) & [TensorFlow Playground (Interactive Browser Visualizer)](https://playground.tensorflow.org/).
