<!-- slides: Lec7_Regularization.pdf -->
# Lecture 7: Regularization

**The story of the lecture in five lines**

1. We care about the error on **new** data, not on the training set. Large networks can memorize, so overfitting is the main danger.
2. **Norm penalties** keep the weights small (L2) or make many of them zero (L1).
3. **More data** is the best remedy. Augmentation, noise, transfer and multi-task learning are ways to get it cheaply.
4. **Early stopping** is the cheapest method, and SGD itself regularizes without being asked.
5. **Dropout** approximates averaging an exponential number of networks.

**A map to remember everything** (slide 80). Every method follows at least one of these principles:

| Principle | Methods |
|---|---|
| Make the function **smoother** | L2/L1, early stopping, input noise, label smoothing |
| **More data** | augmentation, input noise, transfer, multi-task, self-supervised learning |
| **Combine** models | ensembles, bagging, dropout, Bayesian approach |
| Find **wider minima** | implicit regularization of SGD, weight noise, dropout |

---
## 1. Generalization

### 1.1 What we assume and what we want (slides 4–7)

!fig[4 0 0.28 1 1] Training and test sets are drawn independently from the same unknown distribution.

We assume training and test data are **i.i.d.** samples from the same *data-generating distribution*. Without this, the training set would tell us nothing about the test set.

**Generalization** is the ability to perform well on previously unseen inputs. Two things are needed:

1. a **small training error**, otherwise the model **underfits**
2. a **small gap** between training and test error, otherwise it **overfits**

!fig[7 0 0.28 1 1] How to diagnose the problem from the learning curves.

| You see | Diagnosis | What to do |
|---|---|---|
| Both errors high | underfitting | larger model, longer training, less regularization |
| Training low, validation high | overfitting | more data, more regularization |
| Both low and close | good | – |

### 1.2 Capacity, bias and variance (slides 9–10)

**Capacity** is the range of functions a model can fit. On the same 10 points, a polynomial of degree 1 underfits, degree 3 is right, degree 9 passes through every point but wiggles between them.

!fig[10 0.4 0.1 1 0.95] As capacity grows, bias falls and variance rises. The test error is lowest in between.

$$\text{error}=\text{bias}^2+\text{variance}+\sigma^2$$

Imagine training the same model on many different datasets:

- **Bias:** how far the *average* prediction is from the truth. The model is too simple.
- **Variance:** how much predictions *change* from one dataset to another. The model follows the noise of its sample.
- **$\sigma^2$:** the noise in the data itself, which no model can remove.

Regularization and more data reduce the **variance**. Regularization pays with a little more bias.

### 1.3 Double descent (slide 11)

!fig[11 0.4 0.08 1 0.95] The test error peaks where the model barely fits the training data, then falls again.

The classical U-shape is not the whole story. At the **interpolation threshold** there are just enough parameters to fit the training data exactly: essentially one solution exists, and it must bend wildly to hit every noisy point. With **many more** parameters there are many perfect solutions, and training tends to pick a smooth one. This helps explain why huge networks generalize (Belkin et al., 2019).

### 1.4 What regularization is (slides 12–18)

> "Any modification we make to a learning algorithm that is intended to reduce its **generalization error** but not its **training error**." (Goodfellow, Bengio & Courville, §5.2.2)

The best model in practice is almost always a **large model, regularized appropriately**, rather than a model of exactly the right size.

---
## 2. Norm penalties

### 2.1 The general form (slides 20–24)

$$\tilde J(\Theta)=J(\Theta)+\lambda\,\Omega(\Theta)$$

$\Omega$ measures how "large" the weights are and $\lambda\ge0$ how much we care. $\lambda=0$ means no regularization; with $\lambda$ too large the model underfits:

!fig[22 0.1 0.09 0.9 0.84] From overfitting (λ = 0) to underfitting (large λ). Black: true function. Cyan: the fit.

- **One $\lambda$ per layer** would be ideal, but there would be too many to tune. In practice one value is shared.
- **Biases are not penalized.** A bias controls one unit and needs little data to fit well. Penalizing it easily causes underfitting.

### 2.2 L2, or weight decay (slides 25–26)

$$\tilde J(\Theta)=J(\Theta)+\frac\lambda2\sum_{\ell=1}^L\lVert\Theta^{(\ell)}\rVert_F^2$$

The squared Frobenius norm is just the sum of all the squared entries. The gradient of $\frac\lambda2\theta^2$ is $\lambda\theta$ (the ½ is there to cancel the 2), so the update becomes

$$\Theta^{(\ell)}\leftarrow\Theta^{(\ell)}-\eta\big(\nabla_{\Theta^{(\ell)}}J+\lambda\Theta^{(\ell)}\big)=\underbrace{(1-\eta\lambda)}_{\text{slightly less than 1}}\Theta^{(\ell)}-\eta\nabla_{\Theta^{(\ell)}}J$$

Before each step the weights **shrink by a constant factor**, hence the name *weight decay*. Only the weights that the data keep pushing stay large.

### 2.3 L1 and sparsity (slides 27–29)

$$\tilde J(\Theta)=J(\Theta)+\lambda\sum_\ell\lVert\Theta^{(\ell)}\rVert_1,\qquad\Theta^{(\ell)}\leftarrow\Theta^{(\ell)}-\eta\lambda\,\mathrm{sign}(\Theta^{(\ell)})-\eta\nabla_{\Theta^{(\ell)}}J$$

**Why does L1 give exact zeros, and L2 does not?** Compare the pull towards zero:

- **L2** pulls with force $\lambda\theta$, **proportional** to the weight. As the weight gets small, so does the pull. It gets close to zero but never arrives.
- **L1** pulls with **constant** force $\lambda$, however small the weight is. If the data push less than $\lambda$, the weight goes all the way to 0.

This makes L1 a **feature selection** method: a feature with weight zero can be removed. With a linear model and least squares it is called **LASSO** (Tibshirani, 1996).

**The geometric view** (the figure examiners like):

!fig[30 0.38 0.15 1 0.85] The solution is where the contours of the cost first touch the ball of the penalty.

The diamond of L1 has **corners on the axes**, and the contours usually touch a corner first. On a corner, one coordinate is zero. The L2 circle has no corners, so the contact point is almost never on an axis.

### 2.4 Why small weights reduce overfitting (slide 31)

1. **Smaller effective network:** units with weights near zero barely contribute.
2. **Closer to linear:** small weights give small pre-activations, where tanh or sigmoid are almost linear. The function is smoother.

> **Say it at the oral.** L2 shrinks all the weights proportionally and gives small, spread-out values. L1 pulls with constant force and gives exact zeros, so it also selects features.

```python
# [Written for these notes: 20 features, only 3 are useful]
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, matplotlib.pyplot as plt, math, copy

torch.manual_seed(0)
X = torch.randn(60, 20); true = torch.zeros(20); true[:3] = torch.tensor([3., -2., 1.5])
y = X @ true + 0.5 * torch.randn(60)

def fit(penalty, lam, steps=3000, lr=0.02):
    w = torch.zeros(20)
    for _ in range(steps):
        w = w - lr * (X.T @ (X @ w - y) / len(X))                             # data term
        if penalty == "L2": w = (1 - lr * lam) * w                            # shrink by a factor
        if penalty == "L1": w = w.sign() * (w.abs() - lr * lam).clamp(min=0)  # constant pull, stop at 0
    return w

fig, axes = plt.subplots(1, 3, figsize=(14, 2.8), sharey=True)
for ax, (p, lam) in zip(axes, [("none", 0), ("L2", 0.3), ("L1", 0.3)]):
    w = fit(p, lam); ax.bar(range(20), w, color="teal"); ax.plot(range(20), true, "x", c="tab:orange")
    ax.set_title(f"{p}: {(w == 0).sum().item()} weights are exactly 0")
axes[0].set_ylabel("weight (x = true)"); plt.show()
```

(The L1 update stops at 0 instead of jumping to the other side. Plain `sign` steps would oscillate around it.)

**Weight decay on a network** (Lab 2, section 5.1): 30 noisy points and 66,000 parameters.

```python
# [From Lab 2, section 5.1]
torch.manual_seed(0)
x_toy = torch.rand(30, 1) * 2 - 1                           # 30 points in [-1, 1]
y_toy = torch.sin(3 * x_toy) + 0.4 * torch.randn(30, 1)     # true function + noise
x_grid = torch.linspace(-1, 1, 400).unsqueeze(1)

def fit_toy(weight_decay=0.0, steps=3000):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=weight_decay)
    for step in range(steps + 1):
        loss = ((model(x_toy) - y_toy) ** 2).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    return model

plt.figure(figsize=(7, 3.5))
plt.plot(x_grid, torch.sin(3 * x_grid), "k--", lw=1, label="true function sin(3x)")
plt.scatter(x_toy, y_toy, color="k", zorder=3, label="training points")
for wd in [0.0, 1.0]:
    model = fit_toy(wd)
    with torch.no_grad():
        p = model(x_grid)
    err = ((p - torch.sin(3 * x_grid)) ** 2).mean().item()
    plt.plot(x_grid, p, lw=2, label=f"weight decay {wd} (error vs true function {err:.3f})")
plt.ylim(-2, 2); plt.legend(fontsize=8, loc="lower right"); plt.show()
```

---
## 3. Data augmentation and noise

### 3.1 Data augmentation (slides 33–37)

!fig[33 0.38 0.2 1 0.7] One image becomes many. The label stays the same.

The best way to generalize is to have more data. When we can't, we create new pairs $(x,y)$ by **transforming $x$ and keeping $y$**. In doing so we teach the network what should **not** matter (*invariance*).

- **Easy for classification**, where the label does not change. **Hard elsewhere**: for density estimation, inventing new samples would require knowing the density already.
- **Do not change the class.** Flipping turns "b" into "d", and a 180° rotation turns "6" into "9".
- Some transformations are hard to do, such as out-of-plane rotations.
- Small **translations** help even for CNNs, which are built to handle them.
- **Audio:** pitch shift, time stretch. **Text:** synonyms, typos, swapped letters.

### 3.2 Adding noise is like an L2 penalty (slides 38–41)

Take a linear output $\hat y=\sum_i\theta_ix_i$ and add independent noise $\epsilon_i\sim\mathcal N(0,\sigma_i^2)$ to each input. The output becomes $\hat y+\sum_i\theta_i\epsilon_i$. The expected squared error is

$$\begin{aligned}
\mathbb E_\epsilon\Big[\big((\hat y-y)+\textstyle\sum_i\theta_i\epsilon_i\big)^2\Big]
&=(\hat y-y)^2+2(\hat y-y)\sum_i\theta_i\underbrace{\mathbb E[\epsilon_i]}_{=0}+\sum_{i,j}\theta_i\theta_j\underbrace{\mathbb E[\epsilon_i\epsilon_j]}_{=\sigma_i^2\text{ if }i=j,\text{ else }0}\\
&=(\hat y-y)^2+\sum_i\sigma_i^2\,\theta_i^2
\end{aligned}$$

1. Expand the square $(a+b)^2$.
2. The cross term disappears because the noise has **zero mean**.
3. In the last term only $i=j$ survives because the noises are **independent**.

What remains is the original error **plus an L2 penalty**, with strength $\sigma_i^2$. Intuitively, a large weight amplifies the noise, so the network learns to avoid large weights.

```python
# [Written for these notes: checking the formula by simulation]
torch.manual_seed(0)
theta, x, y_t, sigma = torch.tensor([1.0, -2.0, 0.5]), torch.tensor([0.3, 1.0, -1.0]), 0.2, 0.4
noisy = ((x + sigma * torch.randn(1_000_000, 3)) @ theta - y_t) ** 2
print(f"average error with noisy inputs: {noisy.mean():.3f}")
print(f"clean error + sigma^2 * sum(theta^2): {(x @ theta - y_t)**2 + sigma**2 * (theta**2).sum():.3f}")
```

### 3.3 Where else can we add noise? (slides 42–43)

| Where | Effect |
|---|---|
| **Inputs** | a smoother function |
| **Weights** | pushes training towards **wide, flat minima**, where small changes in the weights matter little |
| **Labels** | **label smoothing**: replace the target 1 with e.g. 0.9 and spread the rest |

**Why label smoothing?** With a target of exactly 1, cross-entropy keeps pushing the correct logit towards infinity, because a softmax never reaches 1. The network becomes over-confident. A target of 0.9 has a finite solution.

Input noise is also the basis of the **denoising autoencoder**, which reconstructs the clean input from a corrupted one (Lecture 14).

---
## 4. Early stopping and implicit regularization

### 4.1 Early stopping (slides 45–48)

!fig[45 0.38 0.2 1 0.8] The training loss keeps falling. The validation loss reaches a minimum and then slowly rises.

**Procedure.** Every $T$ steps, measure the validation error. If it is the best so far, **save a copy** of the weights. If it has not improved for $P$ checks in a row (*patience*), stop. Return the **best** weights, not the last ones.

The patience is needed because validation curves are noisy. The number of training steps becomes a hyperparameter that is tuned **in a single run**.

**Why it works: it is like L2.** Weights start near zero and grow with training. Stopping early leaves them small. For a quadratic cost the equivalence can be made precise: $\tau$ steps with learning rate $\eta$ behave like an L2 penalty with

$$\lambda\approx\frac1{\tau\eta}$$

More steps or larger steps mean less regularization, as expected.

**Using the validation data too.** Once the best number of steps $k^\star$ is known, start again and train on training + validation data for $k^\star$ steps.

**Caveat:** in very large models the validation error can fall again much later (*epoch-wise double descent*).

### 4.2 Implicit regularization (slides 49–50)

The optimizer itself prefers some solutions over others. With a finite learning rate, gradient descent behaves as if it minimized a modified cost:

$$\tilde J_{GD}(\Theta)=J(\Theta)+\frac\eta4\lVert\nabla_\Theta J(\Theta)\rVert^2$$

The extra term is large where the surface is steep, so the path is pushed away from steep regions. With $K$ mini-batches per epoch, SGD adds a second term:

$$\tilde J_{SGD}(\Theta)=\tilde J_{GD}(\Theta)+\frac\eta{4K}\sum_{k=1}^K\lVert\nabla_\Theta J_{\mathcal B_k}(\Theta)-\nabla_\Theta J(\Theta)\rVert^2$$

This is the **variance of the mini-batch gradients**: SGD prefers places where all the batches agree. Smaller batches are noisier, so the penalty is stronger. That may explain why **small batches often generalize better**. *(Barrett & Dherin, 2021; Smith et al., 2021; Prince §9.2.)*

You don't need to derive these. Remember the message: *finite steps avoid steep regions, and mini-batches prefer agreement*.

---
## 5. Multi-task learning and parameter sharing

### 5.1 Multi-task, transfer, self-supervised (slides 52–58)

!fig[52 0.48 0.1 0.9 0.95] The tasks share the input and the first representation, then split.

**Multi-task learning.** Several supervised tasks share the **lower layers** (generic parameters) and have their own **upper layers** (task-specific). The shared part sees the examples of all the tasks, as if it had more data, and must find features that are useful for all. It only works if the tasks **really have something in common**. Example: from a street image, predict segmentation and depth together.

!fig[58 0.38 0.1 1 0.98] Three ways to borrow data: transfer (a), multi-task (b), self-supervised (c).

| | How it works | When |
|---|---|---|
| **Transfer** | pre-train on a related task with plenty of data, replace the last layers, fine-tune | your dataset is small |
| **Multi-task** | learn several tasks at the same time | several labels for the same inputs |
| **Self-supervised** | hide part of the input and predict it | you have no labels |

### 5.2 Tying and sharing (slides 59–63)

- **Parameter tying (soft):** two sets of weights should be *similar*. Add a penalty $\Omega=\lVert\Theta^{(A)}-\Theta^{(B)}\rVert_F^2$. Example: two models for the same classes on slightly different inputs.
- **Parameter sharing (hard):** they are **exactly the same** weights. It also saves memory, because they are stored once.

The most important example is the **convolution**: the same small filter is used at every position.

!fig[62 0.4 0.1 1 0.9] A kernel of size 3 slides over the input. The same three weights are used everywhere.

Here there are 3 parameters instead of $8\times6=48$ for a fully connected layer. The assumption behind it is that a pattern useful in one place is useful elsewhere: a cat moved by one pixel is still a cat. Lecture 8 develops this.

---
## 6. Ensembles and dropout

### 6.1 Ensembles and the Bayesian view (slides 65–66)

**Ensemble:** train several models and average (or vote). Different models make **different errors**, which partly cancel.

**Why it works.** If $k$ models have errors with variance $v$ and the errors are independent, the average has variance $v/k$. If they all make the same errors, nothing is gained. So the models must be **different**.

**Bagging** makes them different by training each one on a **resample with replacement** of the training set.

**Bayesian approach:** an infinite, weighted ensemble. Instead of one best $\Theta$, keep a probability for every $\Theta$ and average all the predictions:

$$P(\Theta\mid\mathcal D)\propto P(\Theta)\prod_{i=1}^NP(\mathbf y_i\mid\mathbf x_i,\Theta),\qquad P(\mathbf y\mid\mathbf x,\mathcal D)=\int P(\mathbf y\mid\mathbf x,\Theta)\,P(\Theta\mid\mathcal D)\,d\Theta$$

The first is *prior × likelihood*. The integral is **intractable** for deep networks, so it is always approximated.

---
### 6.2 Paper: Dropout (2014, slides 67–77)

*Srivastava, Hinton, Krizhevsky, Sutskever, Salakhutdinov, JMLR 2014. First version: Hinton et al., 2012, [arXiv:1207.0580](https://arxiv.org/abs/1207.0580)*

**The problem.** Averaging many large networks works very well, but training and running them is too expensive.

!fig[68 0.4 0.2 1 0.75] At each training step a random subset of units is switched off.

**Training.** For every example, sample a binary mask and multiply:

$$\mathbf a^{(\ell)}=\mathbf m^{(\ell)}\odot h(\mathbf z^{(\ell)}),\qquad m_j^{(\ell)}\sim\mathrm{Bernoulli}(p)$$

On the slides $p$ is the probability of **keeping** a unit (typically 0.8 for inputs, 0.5 for hidden units). *Careful: in PyTorch, `nn.Dropout(p)` uses $p$ for the probability of **dropping**.* Dropped units output 0 and receive no gradient.

**Why it works: three explanations**

1. **No co-adaptation.** A unit cannot rely on a specific partner, which may disappear. Each must learn something useful on its own, so the representation is **redundant**. To recognise a cat you cannot rely on the ear alone.
2. **An ensemble of sub-networks.** With $n$ units there are $2^n$ masks, and each gives a different network. All of them **share their weights**.
3. **It removes kinks** (below). Several units may conspire to create a bump far from the data, which the loss does not see. When one is dropped, the output changes a lot, and the next gradient steps fix it.

!fig[70 0.1 0.28 0.9 0.68] The kink disappears after 2000 steps with dropout.

| | Bagging | Dropout |
|---|---|---|
| Number of models | a few, e.g. 5–10 | exponentially many |
| Parameters | independent | **shared** |
| Training | each model to convergence | each sub-network for about one step |
| Cost | $k$ times | about the same as one network |

**At test time there are two options**

| | Classical (weight scaling) | Monte Carlo dropout |
|---|---|---|
| Masks | **off**, weights multiplied by $p$ | **on**, a new one each pass |
| Passes | 1, deterministic | $T$, stochastic |
| Output | $\hat y$ | $\hat y$ **and its uncertainty** |

**Why multiply by $p$?** In training a unit is present only a fraction $p$ of the time, so the next layer receives on average $p\cdot a$. At test time all units are on and the sum would be too large. Multiplying the outgoing weights by $p$ restores the expected value.

**Inverted dropout** does the correction in training instead, multiplying the kept units by $1/p$ (this is the "Bernoulli, rescaled" box of slide 78). Then the test network needs no change. This is what PyTorch does.

**Monte Carlo dropout** (Gal & Ghahramani, 2016): keep the masks on, make $T$ predictions and look at their mean and spread:

$$\bar y=\frac1T\sum_{t=1}^Tf(\mathbf x;\Theta,\mathbf m^{(t)}),\qquad\hat\sigma^2=\frac1T\sum_{t=1}^T\big(f(\mathbf x;\Theta,\mathbf m^{(t)})-\bar y\big)^2$$

The spread grows far from the training data, so the model can say "I don't know". It can be read as approximate Bayesian inference.

!fig[77 0.4 0.12 1 0.88] MNIST: every architecture improves with dropout.

```python
# [Written for these notes: the expected value, then Monte Carlo dropout]
torch.manual_seed(0)
a = torch.ones(100_000); keep = 0.5
mask = torch.bernoulli(torch.full_like(a, keep))
print(f"training, plain mask: {(a * mask).mean():.3f}   inverted (x 1/p): {(a * mask / keep).mean():.3f}   test, all units on: {a.mean():.3f}")

x_tr = torch.cat([torch.linspace(-3, -1, 40), torch.linspace(1, 3, 40)])[:, None]     # no data around 0 and outside
y_tr = torch.sin(1.5 * x_tr) + 0.1 * torch.randn_like(x_tr)
net = nn.Sequential(nn.Linear(1, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(2500):
    loss = F.mse_loss(net(x_tr), y_tr); opt.zero_grad(); loss.backward(); opt.step()
g = torch.linspace(-6, 6, 300)[:, None]
with torch.no_grad():
    preds = torch.stack([net(g) for _ in range(200)]).squeeze(-1)                     # net stays in train mode: masks on
m, s = preds.mean(0), preds.std(0)
plt.figure(figsize=(7, 3.2)); plt.fill_between(g[:, 0], m - 2 * s, m + 2 * s, alpha=.3, color="teal", label="mean ± 2 std of 200 masks")
plt.plot(g, m, c="teal"); plt.scatter(x_tr, y_tr, s=8, c="tab:orange", zorder=3, label="training data")
plt.legend(fontsize=8); plt.title("Monte Carlo dropout: uncertainty grows away from the data"); plt.show()
```

**Variants** (slide 78): **DropConnect** drops single weights instead of units. **Spatial dropout** and **DropBlock** drop whole channels or regions, because in images neighbouring pixels carry the same information and dropping one is not enough (Lecture 8). **DropPath** drops whole residual blocks.

> **Say it at the oral.** Dropout trains, with shared weights, an exponential number of sub-networks. At test time one pass with scaled weights approximates their average.

---
### 6.3 The complete map (slides 79–80)

!fig[79 0.1 0.12 0.9 0.85] Regularization methods grouped by principle. Dropout belongs to two groups.

---
## 7. Back to optimization: AdamW (slides 82–83)

*Loshchilov & Hutter, "Decoupled Weight Decay Regularization", ICLR 2019, [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)*

**The problem.** With plain SGD, "add an L2 penalty to the loss" and "shrink the weights at every step" are the same thing (section 2.2). With **Adam they are not**:

**Adam + L2:** $\ \hat{\mathbf g}\leftarrow\nabla_\Theta J+\lambda\Theta$, and then everything goes through the moments:
$$\Theta\leftarrow\Theta-\eta\,\frac{\hat{\mathbf s}}{\sqrt{\hat{\mathbf r}}+\epsilon}$$

The decay term $\lambda\Theta$ is also divided by $\sqrt{\hat{\mathbf r}}$. So weights with **large gradients are decayed less**, which nobody asked for.

**AdamW:** keep the decay **out** of the gradient and apply it directly:
$$\hat{\mathbf g}\leftarrow\nabla_\Theta J,\qquad\Theta\leftarrow\Theta-\eta\Big(\frac{\hat{\mathbf s}}{\sqrt{\hat{\mathbf r}}+\epsilon}+\lambda\Theta\Big)$$

Now every weight shrinks at the same rate.

!fig[82 0.4 0.15 1 0.97] Test error for many combinations of learning rate and decay. On the right (decoupled) the good region is better aligned with the axes.

**Improvement.** The learning rate and the weight decay become more independent, so they are **easier to tune separately**, and Adam generalizes substantially better, competing with SGD with momentum on image classification. AdamW is the usual choice for Transformers.

```python
# [Written for these notes: the data push two weights with gradients of very different size, zero on average]
def decay(opt_class):
    torch.manual_seed(0)
    w = torch.tensor([1.0, 1.0], requires_grad=True); opt = opt_class([w], lr=1e-3, weight_decay=0.1)
    for t in range(3000):
        opt.zero_grad(); w.grad = torch.tensor([10.0, 0.1]) * (1 if t % 2 else -1); opt.step()
    return w.detach().numpy().round(3)
print("weight with [large, small] gradients, both start at 1")
print("Adam + L2:", decay(torch.optim.Adam), " <- the first is hardly decayed")
print("AdamW    :", decay(torch.optim.AdamW), " <- the same decay for both")
```

---
## 8. Exam practice

<details><summary><b>1. What is regularization?</b></summary>

Any modification to a learning algorithm intended to reduce the generalization error but not the training error. It reduces variance, usually at the price of a little bias.
</details>

<details><summary><b>2. Compare L1 and L2. Why does L1 produce sparsity?</b></summary>

L2 adds (λ/2)‖Θ‖², its gradient is λθ, so weights shrink in proportion to their size and never reach zero. L1 adds λ‖Θ‖₁, its gradient has constant size λ, so small weights go exactly to zero. Geometrically, the L1 ball has corners on the axes, where the contours of the cost usually touch it.
</details>

<details><summary><b>3. Why is L2 called weight decay? Is it always the same?</b></summary>

Because the update multiplies the weights by (1 − ηλ) before the gradient step. With SGD the penalty and the decay coincide. With Adam they don't: the penalty gets divided by the root of the second moment. AdamW applies the decay directly to the weights.
</details>

<details><summary><b>4. Show that noise on the inputs is equivalent to L2.</b></summary>

For a linear output the noise adds Σθᵢεᵢ. In the expected squared error the cross term is zero because the noise has zero mean, and the noise term gives Σθᵢ²σᵢ². So we get the original error plus a penalty on the squared weights.
</details>

<details><summary><b>5. How does early stopping work, and why does it regularize?</b></summary>

Monitor the validation error, save the best weights and stop after P checks without improvement. Weights start small and grow during training, so stopping early keeps them small, like an L2 penalty with λ ≈ 1/(τη).
</details>

<details><summary><b>6. Explain dropout in training and at test time.</b></summary>

Training: each unit is kept with probability p using a random mask. Test: all the units are on and the weights are multiplied by p so that the expected input of the next layer is the same. With inverted dropout the division by p is done in training. Monte Carlo dropout keeps the masks on and gives an uncertainty estimate.
</details>

<details><summary><b>7. Why does dropout work? How does it differ from bagging?</b></summary>

It prevents co-adaptation, so features are redundant, and it approximates an ensemble of exponentially many sub-networks. In bagging the models are independent and fully trained. In dropout they share the weights, so the cost is about that of one network.
</details>

<details><summary><b>8. What is the bias–variance trade-off? And double descent?</b></summary>

Error = bias² + variance + noise. Simple models have high bias, complex ones high variance, so the test error is U-shaped. Double descent: past the interpolation threshold, with many more parameters than needed to fit the data, the test error falls again.
</details>

<details><summary><b>9. When does data augmentation fail?</b></summary>

When the transformation changes the label (6 and 9, b and d), or for tasks such as density estimation, where creating new samples would require already knowing the solution.
</details>

<details><summary><b>10. How can SGD regularize without an explicit penalty?</b></summary>

With finite steps, gradient descent behaves as if the cost had an additional squared gradient norm, so it avoids steep regions. SGD also penalizes the variance of the mini-batch gradients. Smaller batches have a stronger effect and often generalize better.
</details>

---
## Sources

**Books:** Goodfellow et al., [*Deep Learning*](https://www.deeplearningbook.org), ch. 7 and §5.2. Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 9.

**Papers opened while writing:** [Dropout, 2012 version](https://arxiv.org/abs/1207.0580), [AdamW](https://arxiv.org/abs/1711.05101).

**Cited as on the slides, not opened:** Srivastava et al. 2014; Gal & Ghahramani 2016; Tibshirani 1996; Bishop 1995; Belkin et al. 2019; Barrett & Dherin 2021; Smith et al. 2021; Müller et al. 2019; Wan et al. 2013; Kendall et al. 2018.

**Code:** cells marked *From Lab 2* come from the course labs (D. Berasi). Cells marked *Written for these notes* do not.
