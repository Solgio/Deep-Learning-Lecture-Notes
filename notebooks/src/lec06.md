<!-- slides: Lec6_Optimization.pdf -->
# Lecture 6: Optimization

**The story of the lecture in five lines**

1. Using all the data for each step is exact but slow. A **mini-batch** gives a noisy but cheap estimate, and that is what everyone uses.
2. On narrow valleys SGD zig-zags. **Momentum** averages past gradients, so the zig-zags cancel.
3. One learning rate for all parameters is not ideal. **AdaGrad** and **RMSProp** give each parameter its own.
4. **Adam = momentum + RMSProp + bias correction.**
5. **Normalization layers** (batch, layer, instance) make the problem itself easier to optimize.

| Symbol | Meaning |
|---|---|
| $\hat{\mathbf g}$ | estimate of the gradient of the cost |
| $\eta$ | learning rate |
| $N,\ B$ | dataset size, mini-batch size |
| $\mathbf v,\ \alpha$ | velocity, and momentum coefficient |
| $\mathbf r,\ \rho$ | accumulated squared gradients, and their decay rate |
| $\epsilon$ | tiny constant that avoids division by zero |

---
## 1. Gradient descent: batch, stochastic, mini-batch

### 1.1 Three ways to estimate the same gradient (slides 5–14)

!fig[10 0.4 0.1 1 1] Batch (teal) follows a smooth path. Stochastic (orange) wanders, but each step is N times cheaper.

| | Gradient estimate | Pros | Cons |
|---|---|---|---|
| **Batch** | average over all $N$ examples | exact, smooth path | one update needs the whole dataset |
| **Stochastic** (1 example) | $\nabla_\Theta\mathcal L(\mathbf y_i,f(\mathbf x_i;\Theta))$ | very cheap | very noisy |
| **Mini-batch** ($B$ examples) | $\frac1B\nabla_\Theta\sum_{i\in\mathcal B}\mathcal L(\mathbf y_i,f(\mathbf x_i;\Theta))$ | cheap *and* less noisy | one more hyperparameter, $B$ |

All are followed by the same update, $\Theta\leftarrow\Theta-\eta\,\hat{\mathbf g}$.

**Why is one random example enough?** The cost is an *average* over the data (Lecture 4, section 1.1). A random example gives the right gradient **on average** (an *unbiased* estimate), just with noise. Averaging $B$ examples divides the standard deviation of the noise by $\sqrt B$. So 100 times more work only gives 10 times less noise, and small batches are a good deal.

**Advantages of mini-batches:** the cost of one update does not depend on $N$; the dataset does not need to fit in memory; the examples are processed in parallel on the GPU. Sizes that are powers of 2 often run faster.

**The noise can help:** it pushes the parameters off saddle points and out of poor minima, as in this figure from Prince's book:

!fig[12 0.030 0.078 0.850 0.850] Same surface, same starting point. Plain gradient descent gets stuck depending on where it starts. SGD can cross into a better valley.

**Vocabulary:** an *iteration* is one update; an *epoch* is one pass over the whole dataset, i.e. $N/B$ iterations.

### 1.2 The learning rate and its schedule (slides 8–9)

The learning rate is the most important hyperparameter. Too **large**: big oscillations, or divergence. Too **small**: learning is very slow.

With SGD the noise never disappears, even at the minimum, so a constant $\eta$ keeps bouncing around it. That is why we **decay** the learning rate:

!fig[8 0.42 0.15 1 0.9] Linear decay until iteration τ, then constant.

$$\eta_k=\Big(1-\frac k\tau\Big)\eta_0+\frac k\tau\,\eta_\tau\qquad(k\le\tau)$$

At $k=0$ this is $\eta_0$, at $k=\tau$ it is $\eta_\tau$, and in between a straight line. The final rate is typically about 1% of $\eta_0$. In practice, **look at the learning curves**.

> **Say it at the oral.** A mini-batch gradient is an unbiased, noisy estimate of the true one. Its cost does not depend on the dataset size, and the learning rate must decay because the noise does not vanish at the minimum.

---
## 2. Momentum

### 2.1 The problem and the idea (slides 16–22)

!fig[21 0 0.3 1 0.95] Left: plain SGD bounces across the valley. Right: with momentum the bounces cancel.

On an **elongated** surface the gradient mostly points *across* the valley, not *along* it. A single learning rate cannot satisfy both directions: large enough for the flat one means jumping back and forth on the steep one.

**The idea:** accumulate a **velocity**, like a ball rolling downhill.

$$\mathbf v\leftarrow\alpha\,\mathbf v-\eta\,\hat{\mathbf g},\qquad\Theta\leftarrow\Theta+\mathbf v$$

- **Across** the valley, gradients alternate sign, so they **cancel** in the average.
- **Along** the valley, they always agree, so they **add up**.

**The role of $\alpha\in[0,1)$:** how much of the past we keep. Unrolling the formula shows an exponentially decaying sum:

$$\mathbf v_t=-\eta\big(\hat{\mathbf g}_t+\alpha\,\hat{\mathbf g}_{t-1}+\alpha^2\hat{\mathbf g}_{t-2}+\dots\big)$$

If the gradient is constant, the sum converges to $\dfrac{\eta}{1-\alpha}\lVert\hat{\mathbf g}\rVert$. With $\alpha=0.9$ the maximum speed is **10 times** that of plain SGD. Usual values are 0.8 or 0.9.

**The drawback:** like a heavy ball, it can **overshoot** the minimum and come back (slide 23). It still arrives sooner.

### 2.2 Nesterov momentum (slides 24–29)

!fig[24 0 0.28 1 1] Same two arrows. Nesterov computes the gradient after the momentum step.

Momentum takes two steps: the old velocity $\alpha\mathbf v$ and the gradient. We already know that $\alpha\mathbf v$ will be applied. So why compute the gradient at the *old* position?

1. **Jump** along the velocity: $\tilde\Theta=\Theta+\alpha\mathbf v$
2. **Look** at the gradient there: $\hat{\mathbf g}=\nabla_\Theta\mathcal L(\mathbf y_i,f(\mathbf x_i;\tilde\Theta))$
3. **Correct**: $\mathbf v\leftarrow\alpha\mathbf v-\eta\,\hat{\mathbf g}$, then $\Theta\leftarrow\Theta+\mathbf v$

If the velocity is about to overshoot, the gradient at the look-ahead point already points back, so the brake arrives **one step earlier**. The cost is the same: one gradient per step.

> **Say it at the oral.** The only difference between Nesterov and standard momentum is *where* the gradient is evaluated: at the look-ahead point instead of the current one.

---
## 3. Adaptive learning rates

!fig[32 0 0.28 1 0.78] Left: all directions are alike, and one learning rate is fine. Right: each direction needs its own.

### 3.1 AdaGrad (slides 33–34)

*Duchi, Hazan & Singer, JMLR 2011*

**Idea:** divide the step of each parameter by the size of the gradients it has received **so far**.

$$\mathbf r\leftarrow\mathbf r+\hat{\mathbf g}\odot\hat{\mathbf g},\qquad\Theta\leftarrow\Theta-\frac{\eta}{\epsilon+\sqrt{\mathbf r}}\odot\hat{\mathbf g}$$

- The square makes everything positive, and the square root brings it back to the scale of a gradient.
- **Steep** direction: large gradients, large $\mathbf r$, small steps. **Flat** direction: the opposite.
- It suits **sparse** features: a rarely active parameter keeps a large learning rate.

**Problem:** $\mathbf r$ only **grows**, so the learning rate can only shrink. On a non-convex problem it may become almost zero before reaching a good region.

### 3.2 RMSProp (slides 35–38)

**Idea:** forget the distant past. Replace the sum with an **exponentially decaying average**:

$$\mathbf r\leftarrow\rho\,\mathbf r+(1-\rho)\,\hat{\mathbf g}\odot\hat{\mathbf g},\qquad\Theta\leftarrow\Theta-\frac{\eta}{\sqrt{\epsilon+\mathbf r}}\odot\hat{\mathbf g}$$

Now $\mathbf r$ can go **down** again when gradients become small, so learning does not stall. It can be combined with Nesterov momentum: take the look-ahead step, then use the rescaled gradient in the velocity.

### 3.3 Paper: Adam (2015, slides 39–40)

*Kingma & Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015, [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)*

**The problem.** Momentum fixes the *direction*, RMSProp fixes the *scale*. We want both, with little tuning.

$$\begin{aligned}
\mathbf s&\leftarrow\rho_1\mathbf s+(1-\rho_1)\,\hat{\mathbf g}&&\text{first moment: the average gradient (momentum)}\\
\mathbf r&\leftarrow\rho_2\mathbf r+(1-\rho_2)\,\hat{\mathbf g}\odot\hat{\mathbf g}&&\text{second moment: the average square (RMSProp)}\\
\hat{\mathbf s}&=\frac{\mathbf s}{1-\rho_1^t},\quad\hat{\mathbf r}=\frac{\mathbf r}{1-\rho_2^t}&&\text{bias correction}\\
\Theta&\leftarrow\Theta-\eta\,\frac{\hat{\mathbf s}}{\sqrt{\hat{\mathbf r}}+\epsilon}
\end{aligned}$$

Defaults: $\eta=0.001,\ \rho_1=0.9,\ \rho_2=0.999,\ \epsilon=10^{-8}$. (The paper calls them $\alpha,\beta_1,\beta_2$ and names the moments $m,v$.)

**Why the bias correction?** Both averages start at **zero**, so at the beginning they are too small. At the first step $\mathbf s=(1-0.9)\hat{\mathbf g}=0.1\,\hat{\mathbf g}$, ten times too small. Dividing by $1-\rho_1^1=0.1$ gives back exactly $\hat{\mathbf g}$. As $t$ grows, $\rho^t\to0$ and the correction disappears.

It matters most for $\mathbf r$, because $\rho_2=0.999$ needs about a thousand steps to warm up. Without correction the denominator would be too small and the first steps **too large**.

**How to read the update:** $\hat{\mathbf s}/\sqrt{\hat{\mathbf r}}$ is like a *signal-to-noise ratio*. If gradients agree, it is close to ±1 and the step is about $\eta$. If they disagree, $\hat{\mathbf s}$ is small and the step is cautious. Rescaling all the gradients does not change it, which is why Adam is robust to the choice of hyperparameters.

> **Say it at the oral.** Adam keeps a moving average of the gradient and of its square, corrects both because they start at zero, and divides one by the root of the other. Every parameter gets a direction with momentum and a step of its own size.

---
### 3.4 All the rules on one page (slide 41)

!fig[41 0 0.31 1 0.95] The six update rules of the lecture.

| Optimizer | What it adds | Weak point |
|---|---|---|
| SGD | – | zig-zags, one $\eta$ for all |
| Momentum | averages the direction | overshoots |
| Nesterov | looks ahead before correcting | needs the gradient at another point |
| AdaGrad | one step size per parameter | the learning rate only shrinks |
| RMSProp | forgets old gradients | no momentum by default |
| Adam | momentum + RMSProp + correction | with a fixed $\eta$ it can circle around the minimum |

**See it on a valley** (Lab 2, section 4), steep along $\theta_2$ and almost flat along $\theta_1$:

```python
# [From Lab 2, section 4]
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, matplotlib.pyplot as plt, math

def valley(theta):
    return 0.01 * theta[0] ** 2 + 2.0 * theta[1] ** 2

optimizers = {     # learning rates chosen by hand so that each optimizer behaves well
    "SGD":      lambda p: torch.optim.SGD(p, lr=0.45),
    "Momentum": lambda p: torch.optim.SGD(p, lr=0.2, momentum=0.9),
    "RMSProp":  lambda p: torch.optim.RMSprop(p, lr=0.1),
    "Adam":     lambda p: torch.optim.Adam(p, lr=0.5),
}
paths = {}
for name, make_optimizer in optimizers.items():
    theta = torch.tensor([-9.0, 2.0], requires_grad=True)
    optimizer = make_optimizer([theta])
    path = [theta.detach().clone()]
    for _ in range(50):
        optimizer.zero_grad()
        valley(theta).backward()
        optimizer.step()
        path.append(theta.detach().clone())
    paths[name] = torch.stack(path)

t1, t2 = torch.meshgrid(torch.linspace(-10, 10, 300), torch.linspace(-3, 3, 200), indexing="xy")
fig, axes = plt.subplots(2, 2, figsize=(13, 5.5))
for ax, (name, path) in zip(axes.flat, paths.items()):
    ax.contour(t1, t2, valley([t1, t2]), levels=np.logspace(-2, 1.5, 12), cmap="Greys", linewidths=0.6)
    ax.plot(path[:, 0], path[:, 1], "o-", ms=2, lw=1.2, color="tab:red"); ax.plot(0, 0, "k*", ms=12)
    ax.set_xlim(-10, 10); ax.set_ylim(-3, 3); ax.set_title(f"{name}: J = {valley(path[-1]):.1e} after 50 steps")
plt.tight_layout(); plt.show()
```

**Reading the plot.** SGD zig-zags on the steep axis and crawls on the flat one. Momentum builds speed but overshoots. RMSProp goes almost straight. Adam is fast, then circles back.

And Adam written by hand, against PyTorch:

```python
# [Written for these notes: Adam from its formulas]
theta = torch.tensor([-9.0, 2.0]); s = torch.zeros(2); r = torch.zeros(2)
eta, rho1, rho2, eps = 0.5, 0.9, 0.999, 1e-8
for t in range(1, 51):
    g = torch.tensor([0.02, 4.0]) * theta                # gradient of the valley
    s = rho1 * s + (1 - rho1) * g                        # first moment
    r = rho2 * r + (1 - rho2) * g * g                    # second moment
    s_hat, r_hat = s / (1 - rho1**t), r / (1 - rho2**t)  # bias correction
    theta = theta - eta * s_hat / (r_hat.sqrt() + eps)
print("by hand:", theta.numpy().round(5), "  PyTorch:", paths["Adam"][-1].numpy().round(5))
```

---
## 4. Normalization

### 4.1 Before normalization: the scale of the weights (Lab 2, section 3.4)

This is not on the slides, but it explains *why* normalization is needed. A unit sums $n$ terms, so if the inputs have variance $v$ and the weights variance $s^2$, then $z$ has variance about $n\,s^2v$. To keep the signal stable we need $s^2\approx1/n$:

- **Xavier (Glorot)**: $s=\sqrt{1/n}$, for tanh-like units
- **He**: $s=\sqrt{2/n}$, for ReLU, where the 2 compensates for the half of the units that are zeroed

```python
# [Adapted from Lab 2, section 3.4: random inputs instead of CIFAR-10 images]
torch.manual_seed(0); x = torch.randn(512, 256)
scales = {"small: s = 0.01": lambda n: 0.01,
          "He: s = sqrt(2/n)": lambda n: math.sqrt(2 / n),
          "too large: s = 1.5 sqrt(2/n)": lambda n: 1.5 * math.sqrt(2 / n)}
plt.figure(figsize=(7, 3.5))
for name, s in scales.items():
    torch.manual_seed(0); a, stds = x, []
    for layer in range(50):
        n = a.shape[1]
        a = torch.relu(a @ (torch.randn(256, n) * s(n)).T)
        stds.append(a.std().item())
    plt.semilogy(range(1, 51), stds, "o-", ms=3, label=name)
plt.xlabel("layer"); plt.ylabel("std of the activations (log)"); plt.legend(fontsize=8); plt.title("50 ReLU layers with random weights"); plt.show()
```

A good initialization fixes the scale **at the start**, but the weights change during training. Normalization fixes it **at every step**.

### 4.2 Internal covariate shift (slide 44)

!fig[44 0 0.28 1 0.98] While the first layers learn, the inputs of the later layers keep moving.

1. **Moving target:** when earlier layers are updated, the distribution of the inputs of later layers changes, so they must keep re-adapting.
2. **Saturation:** inputs can drift into the flat parts of a sigmoid or tanh, where gradients are tiny.

---
### 4.3 Paper: Batch Normalization (2015, slides 45–52)

*Ioffe & Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", ICML 2015, [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)*

!fig[45 0.6 0.18 1 0.95] BN goes after the linear layer and before the non-linearity.

Write the pre-activations of a layer for a mini-batch as a matrix $Z\in\mathbb R^{B\times n_\ell}$: **rows are examples, columns are units**.

**Step 1: normalize each column** (each unit, over the batch):

$$\mu_j=\frac1B\sum_{i=1}^Bz_{ij},\qquad\sigma_j=\sqrt{\epsilon+\frac1B\sum_{i=1}^B(z_{ij}-\mu_j)^2},\qquad Z'=\frac{Z-\boldsymbol\mu}{\boldsymbol\sigma}$$

**Step 2: scale and shift** with two learned parameters per unit:

$$\tilde Z=\boldsymbol\gamma\odot Z'+\boldsymbol\beta$$

**Why undo the normalization?** Forcing mean 0 and variance 1 limits what the network can represent: a sigmoid would only work in its almost linear central part. With $\gamma=\sigma$ and $\beta=\mu$ the network can **recover the original values** if that is best. The point is that mean and scale are now set by *two* parameters, directly, instead of by the interplay of all the earlier weights.

**Training and test are different** (a favourite question):

| | Statistics used |
|---|---|
| **Training** | $\boldsymbol\mu,\boldsymbol\sigma$ of the current mini-batch. Gradients flow through them |
| **Test** | **running averages** collected in training: $\hat{\boldsymbol\mu}\leftarrow\lambda\hat{\boldsymbol\mu}+(1-\lambda)\boldsymbol\mu$, same for $\hat{\boldsymbol\sigma}$ |

At test time the prediction for an image must not depend on which other images are in the batch, and the batch may contain just one. In PyTorch, forgetting `model.eval()` is the classic bug.

**Why it helps**

1. **Better gradient flow:** pre-activations stay in the responsive range.
2. **Higher learning rates:** multiplying the weights before BN by a constant does not change its output, so large steps do not make activations explode.
3. **Less dependence on initialization.**
4. **Mild regularization:** the statistics come from a random mini-batch, which adds noise (Lecture 7).

**Improvement in the paper:** on an ImageNet classifier, BN reaches the same accuracy with **14 times fewer training steps**. An ensemble reached 4.9% top-5 validation error, better than the estimated accuracy of human raters.

**Was the explanation right?** *Santurkar et al., 2018, [arXiv:1805.11604](https://arxiv.org/abs/1805.11604)* show that the stability of the input distributions has **little to do** with the success of BN. They find that BN makes the **loss landscape smoother**, so gradients are more predictive and larger steps are safe. Give both explanations at the oral: the original motivation and the later correction.

**Limits:** it needs reasonably large batches, it behaves differently in training and test, and it is awkward for recurrent networks.

```python
# [Written for these notes: BN by hand, then the benefit of slide 50 on a deep network]
torch.manual_seed(0)
Z = 5 + 3 * torch.randn(32, 4)                            # 32 examples, 4 units, badly scaled
bn = nn.BatchNorm1d(4)
mu, var = Z.mean(0), Z.var(0, unbiased=False)
by_hand = (Z - mu) / torch.sqrt(var + bn.eps)             # gamma = 1 and beta = 0 at the start
print("same as nn.BatchNorm1d (train):", torch.allclose(bn(Z), by_hand, atol=1e-5))
bn.eval()
print("a single example at test time :", bn(Z[:1]).detach().numpy().round(2), " <- running averages, still far from converged after 1 batch")

def spirals(n=300, k=3):                                  # the dataset of Lab 1
    g = torch.Generator().manual_seed(0); X, y = [], []
    for c in range(k):
        r = torch.linspace(0.1, 1, n); t = torch.linspace(0, 4, n) + c * 2 * math.pi / k + 0.15 * torch.randn(n, generator=g)
        X.append(torch.stack([r * t.cos(), r * t.sin()], 1)); y.append(torch.full((n,), c))
    return torch.cat(X), torch.cat(y)
X, y = spirals()
plt.figure(figsize=(7, 3.3))
for use_bn in [False, True]:
    torch.manual_seed(0); layers, d = [], 2
    for _ in range(8):
        layers += [nn.Linear(d, 64)] + ([nn.BatchNorm1d(64)] if use_bn else []) + [nn.ReLU()]; d = 64
    net = nn.Sequential(*layers, nn.Linear(64, 3)); opt = torch.optim.SGD(net.parameters(), lr=0.5); hist = []
    for step in range(400):
        i = torch.randint(0, len(X), (128,))
        loss = F.cross_entropy(net(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step(); hist.append(loss.item())
    plt.plot(np.convolve(hist, np.ones(10) / 10, "valid"), label="with BN" if use_bn else "without BN")
plt.axhline(math.log(3), c="gray", ls=":"); plt.xlabel("step"); plt.ylabel("training loss")
plt.title("8 hidden layers, learning rate 0.5 (dotted: random guessing)"); plt.legend(); plt.show()
```

---
### 4.4 Paper: Layer Normalization (2016, slides 54–56)

*Ba, Kiros & Hinton, [arXiv:1607.06450](https://arxiv.org/abs/1607.06450)*

**The problem with BN:** it depends on the batch size, and it is not obvious how to use it in an RNN, where sequences have different lengths.

**The idea:** "transpose" it. Compute the statistics over **all the units of the layer, for one example**:

$$\mu^{(\ell)}=\frac1{n_\ell}\sum_{j=1}^{n_\ell}z_j^{(\ell)},\qquad\sigma^{(\ell)}=\sqrt{\epsilon+\frac1{n_\ell}\sum_{j=1}^{n_\ell}\big(z_j^{(\ell)}-\mu^{(\ell)}\big)^2}$$

In terms of the matrix $Z$: BN normalizes the **columns**, LN the **rows**. LN also has a learned gain and bias for each unit.

!fig[55 0.42 0.2 1 0.75] N = examples, C = channels, H,W = positions. Blue cells share the same mean and variance.

**Why it is useful:** no dependence between examples, the **same computation in training and test**, any batch size, works in RNNs, and it is standard in **Transformers** (Lecture 12).

### 4.5 Instance Normalization (slide 57)

*Ulyanov, Vedaldi & Lempitsky, [arXiv:1607.08022](https://arxiv.org/abs/1607.08022)*

For images: statistics per example **and** per channel, over the positions only:

$$\mu_{tc}=\frac1{HW}\sum_{l,m}z_{tclm},\qquad z'_{tclm}=\frac{z_{tclm}-\mu_{tc}}{\sqrt{\sigma_{tc}^2+\epsilon}}$$

($t$ = example, $c$ = channel, $(l,m)$ = position.) It removes the **contrast of the single image**, which belongs to its *style* and not to its content. That makes it useful for **style transfer**, and it returns as AdaIN in StyleGAN (Lecture 13).

| | Averages over | Depends on the batch? | Typical use |
|---|---|---|---|
| **Batch** | examples and positions, per channel | yes | CNNs |
| **Layer** | all the units, per example | no | RNNs, Transformers |
| **Instance** | positions, per example and channel | no | style transfer, image generation |

```python
# [Written for these notes: which axes are averaged]
torch.manual_seed(0); x = torch.randn(8, 6, 5, 5)          # (N examples, C channels, H, W)
def normalize(x, dims): return (x - x.mean(dims, keepdim=True)) / (x.var(dims, keepdim=True, unbiased=False) + 1e-5).sqrt()
print("batch   : average over N,H,W ->", torch.allclose(normalize(x, (0, 2, 3)), nn.BatchNorm2d(6)(x), atol=1e-5))
print("layer   : average over C,H,W ->", torch.allclose(normalize(x, (1, 2, 3)), nn.LayerNorm([6, 5, 5])(x), atol=1e-5))
print("instance: average over H,W   ->", torch.allclose(normalize(x, (2, 3)), nn.InstanceNorm2d(6)(x), atol=1e-5))
```

---
## 5. Exam practice

<details><summary><b>1. Compare batch, stochastic and mini-batch gradient descent.</b></summary>

Batch uses all the examples: exact gradient, smooth path, expensive step. Stochastic uses one: cheap but noisy. Mini-batch averages B examples: less noise, cost independent of the dataset size, parallel on GPU. The estimate is unbiased, and the noise (standard deviation) decreases as 1/√B.
</details>

<details><summary><b>2. Why do we decay the learning rate with SGD?</b></summary>

The noise of the mini-batch does not vanish at the minimum. With a constant learning rate the parameters keep bouncing around it. A decreasing one allows large steps at first and precise ones at the end.
</details>

<details><summary><b>3. Explain momentum. Why does it help?</b></summary>

It accumulates a velocity, an exponentially decaying average of past negative gradients. In a narrow valley the components across it change sign and cancel, while those along it add up. The maximum speed is 1/(1−α) times that of SGD. It can overshoot.
</details>

<details><summary><b>4. And Nesterov?</b></summary>

The gradient is evaluated at the look-ahead point Θ + αv instead of Θ. If the velocity is about to overshoot, the gradient there already points back, so the correction arrives one step earlier, at the same cost.
</details>

<details><summary><b>5. Differences between AdaGrad, RMSProp and Adam?</b></summary>

All of them divide each parameter's step by the root of its squared gradients. AdaGrad sums all the history, so the learning rate only shrinks. RMSProp uses a decaying average, so it forgets. Adam adds an average of the gradient (momentum) and corrects the bias due to starting at zero.
</details>

<details><summary><b>6. Why does Adam need bias correction?</b></summary>

The averages start at zero, so in the first steps they underestimate the true values. After t steps the factor is 1 − ρ^t, so dividing by it corrects the estimate. The correction vanishes as t grows.
</details>

<details><summary><b>7. How does batch normalization work, in training and at test time?</b></summary>

Training: each unit is normalized with the mean and standard deviation of the mini-batch, then rescaled with learned γ and β. Test: it uses running averages collected during training, so that the output does not depend on the other examples.
</details>

<details><summary><b>8. Why are γ and β needed?</b></summary>

Forcing mean 0 and variance 1 limits the expressive power. With γ and β the network can choose the best scale, or even restore the original one. Mean and scale become directly learnable.
</details>

<details><summary><b>9. Why does batch norm work?</b></summary>

The original motivation was to reduce internal covariate shift. Santurkar et al. showed this is not the main reason: it makes the loss landscape smoother, so gradients are more reliable and higher learning rates are possible. It also reduces the dependence on initialization and regularizes slightly.
</details>

<details><summary><b>10. Batch norm vs layer norm vs instance norm?</b></summary>

Batch: per channel, over examples and positions. Layer: per example, over all the units. Instance: per example and channel, over positions. Layer norm does not depend on the batch and is the same in training and test, so it is used in RNNs and Transformers. Instance norm removes the contrast of the image, useful for style.
</details>

---
## Sources

**Books:** Goodfellow et al., [*Deep Learning*](https://www.deeplearningbook.org), ch. 8. Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 6 and §11.4.

**Papers opened while writing:** [Adam](https://arxiv.org/abs/1412.6980), [Batch Norm](https://arxiv.org/abs/1502.03167), [How does BN help optimization?](https://arxiv.org/abs/1805.11604), [Layer Norm](https://arxiv.org/abs/1607.06450), [Instance Norm](https://arxiv.org/abs/1607.08022), [Ruder's overview](https://arxiv.org/abs/1609.04747).

**Cited as on the slides or in the labs, not opened:** Duchi et al. 2011; Glorot & Bengio 2010; He et al. 2015 (initialization).

**Code:** cells marked *From / Adapted from Lab 2* come from the course labs (D. Berasi). Cells marked *Written for these notes* do not.
