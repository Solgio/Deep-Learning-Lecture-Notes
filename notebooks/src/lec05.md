<!-- slides: Lec5_Backpropagation.pdf -->
# Lecture 5: Backpropagation

**The story of the lecture in five lines**

1. The perceptron rule needs a target for every unit. Hidden units have no target, so multi-layer networks need another method.
2. **Gradient descent** can train them, if we can compute the gradient of the loss with respect to every weight.
3. **Backpropagation** computes all those derivatives with one forward and one backward pass, by applying the chain rule **from the output backwards** and reusing shared pieces.
4. In matrix form it needs only two operations: multiply by $\Theta^\top$ (linear layer) and by $h'(\mathbf z)$ (activation).
5. The brain probably does not do this. Hinton's **forward-forward** algorithm (2022) is an attempt to learn without a backward pass.

**Two names not to confuse:** *backpropagation* **computes** the gradient; *gradient descent* **uses** it to update the weights.

| Symbol | Meaning |
|---|---|
| $\mathbf z^{(\ell)},\ \mathbf a^{(\ell)}$ | pre-activation and activation of layer $\ell$, with $\mathbf a^{(0)}=\mathbf x$ |
| $\Theta^{(\ell)},\ \boldsymbol\theta_0^{(\ell)}$ | weights and biases of layer $\ell$ |
| $h,\ h'$ | activation function and its derivative |
| $\mathcal L_i$ | loss on example $i$ |
| $\boldsymbol\delta^{(\ell)}=\partial\mathcal L_i/\partial\mathbf z^{(\ell)}$ | *error signal* (backward signal) of layer $\ell$ |
| $\odot$ | element-by-element product |

---
## 1. Learning the weights

### 1.1 The perceptron and its rule (slides 4–6)

!fig[4 0.38 0.1 1 0.9] The perceptron: a weighted sum followed by a hard threshold.

$$\hat y=h(\boldsymbol\theta^\top\mathbf x+\theta_0),\qquad h(z)=\begin{cases}1&z\ge0\\0&z<0\end{cases}$$

It separates two classes with the hyperplane $\boldsymbol\theta^\top\mathbf x+\theta_0=0$, so it only solves **linearly separable** problems.

**The learning rule.** Pick a random example, predict, and update:

$$\boldsymbol\theta\leftarrow\boldsymbol\theta+\eta\,(y_i-\hat y_i)\,\mathbf x_i,\qquad\theta_0\leftarrow\theta_0+\eta\,(y_i-\hat y_i)$$

There are only three cases, which makes it easy to remember:

| Case | $y_i-\hat y_i$ | Effect |
|---|---|---|
| Correct | $0$ | nothing changes |
| Should be 1, predicted 0 | $+1$ | add $\mathbf x_i$: the score of this input goes **up** |
| Should be 0, predicted 1 | $-1$ | subtract $\mathbf x_i$: the score goes **down** |

It has the same *error × input* form as logistic regression (Lecture 4), but $\hat y$ is a hard 0 or 1.

### 1.2 Why it fails with hidden layers (slides 7–9)

!fig[8 0.4 0.05 1 0.7] We know the target of the output units. Nobody tells us the target of the hidden ones.

The rule needs $y_i-\hat y_i$ for **every** unit. The dataset gives a target for the output only, so for a hidden unit "the error" is not defined. This is the **credit assignment problem**: how much is each hidden unit to blame for the final mistake?

There is a second obstacle. The threshold has derivative 0 everywhere (and none at the jump), so gradients cannot pass through it. That is why networks use differentiable activations.

**The solution has two parts:** gradient descent, which moves the weights against the gradient, and backpropagation, which computes that gradient efficiently.

---
## 2. The loss landscape

### 2.1 The gradient (slides 11–13)

!fig[11 0.45 0.05 1 0.95] A cost with two parameters. The arrows on the floor are the gradients: they point uphill.

$$\nabla_\Theta J(\Theta)=\Big[\frac{\partial J}{\partial\theta_1},\frac{\partial J}{\partial\theta_2},\dots,\frac{\partial J}{\partial\theta_P}\Big]^\top$$

- Each component says how fast the cost changes if we move **one** parameter and keep the others fixed.
- The vector points in the direction of **steepest increase**, so we go the opposite way.
- A **stationary point** has $\nabla_\Theta J=\mathbf 0$: a minimum, a maximum or a saddle.

**Batch gradient descent** repeats until a stopping criterion is met:

$$\hat{\mathbf g}\leftarrow\frac1N\nabla_\Theta\sum_{i=1}^N\mathcal L\big(\mathbf y_i,f(\mathbf x_i;\Theta)\big),\qquad\Theta\leftarrow\Theta-\eta\,\hat{\mathbf g}$$

"Batch" means that **all** $N$ examples are used for a single step. Lecture 6 explains why this is wasteful.

### 2.2 Local minima and saddle points (slides 14–18)

!fig[14 0.4 0.1 1 0.8] Gradient descent stops in the first minimum it reaches, which may not be the best one.

Neural networks are **non-convex**, so there are many local minima. For years this pushed researchers towards convex methods such as SVMs. The current view is that local minima exist but are **usually good enough**.

**Saddle points matter more.**

!fig[17 0.45 0.1 1 0.85] A saddle: a minimum along one direction and a maximum along another.

At a saddle the gradient is zero, but some directions go up and others go down.

**Why are they so common in high dimensions?** Think of each direction as a coin that can curve up or down. A minimum needs **all** directions to curve up. With 2 parameters that is easy. With a million, it is very unlikely that all the coins agree, so most stationary points are saddles. *(Intuition behind Dauphin et al., 2014, [arXiv:1406.2572](https://arxiv.org/abs/1406.2572).)* The paper adds that saddles are surrounded by **plateaus** where the gradient is small. Learning slows down there, which gives the illusion of a local minimum.

**Are we stuck?** Only if we are *exactly* on the saddle. Slightly to the side, the gradient pushes us away. The noise of SGD helps, because it is unlikely to leave us exactly on the point.

```python
# [Written for these notes: escaping a saddle, f = a^2 - b^2 near 0 (b^4 keeps it bounded)]
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, matplotlib.pyplot as plt, time

f = lambda t: t[0]**2 - t[1]**2 + 0.25 * t[1]**4        # saddle at (0, 0), minima at b = +-1.41
def descend(start, steps=60, lr=0.1):
    t = torch.tensor(start, requires_grad=True); hist = []
    for _ in range(steps):
        loss = f(t); g, = torch.autograd.grad(loss, t); hist.append(loss.item())
        t = (t - lr * g).detach().requires_grad_()
    return hist

plt.figure(figsize=(6.5, 3.2))
for b0 in [0.0, 1e-4, 1e-2]:
    plt.plot(descend([1.0, b0]), label=f"start at distance {b0} from the saddle line")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(fontsize=8); plt.title("The plateau looks like a minimum, then the loss drops"); plt.show()
```

> **Say it at the oral.** In high dimensions the main obstacle is not bad local minima but saddle points, where the gradient is nearly zero. SGD noise helps to leave them.

---
## 3. Backpropagation

### 3.1 History and the naive alternatives (slides 21–25)

Rumelhart, Hinton & Williams (Nature, 1986) popularised backpropagation and showed that hidden units **learn useful internal representations** by themselves. It answered the 1969 criticism that perceptrons cannot solve XOR.

Why not something simpler, like trying random changes?

| Idea | Why it is too slow |
|---|---|
| Perturb **one weight**, keep the change if the loss improves | At least one forward pass **per weight**. With a million weights, a million passes for one update |
| Perturb **all weights** together and correlate with the loss | Each weight's effect is hidden in the noise of all the others, so many trials are needed |
| Perturb the **activations** | There are fewer of them than weights, so it is better, but still inefficient |

Backpropagation gets **all** the derivatives for roughly the cost of a couple of forward passes.

### 3.2 The idea in a nutshell (slides 27–28)

!fig[27 0 0.3 1 0.9] The three phases: forward, error, backward.

1. **Forward**: compute and **store** $\mathbf z^{(\ell)}$ and $\mathbf a^{(\ell)}$ of every layer.
2. **Error**: compare the output with the target through the loss.
3. **Backward**: send the error signal back, layer by layer.

**The key insight.** We don't know what a hidden unit *should* do, but we can compute **how fast the error changes when its activity changes**. That derivative replaces the missing target. A hidden unit influences many outputs, so we **sum** its effects over all the paths.

### 3.3 Why is the backward order efficient? (slides 29–35)

For SGD we need $\dfrac{\partial\mathcal L_i}{\partial\boldsymbol\theta_0^{(\ell)}}$ and $\dfrac{\partial\mathcal L_i}{\partial\Theta^{(\ell)}}$ for every layer, every example and every iteration.

!fig[32 0 0.3 1 1] A weight of the last layer affects the loss directly.

**Observation 1.** A weight multiplies an activation. If that activation doubles, the weight has twice the effect. So we **need the stored activations**.

!fig[35 0 0.3 1 0.98] A weight of the first layer acts through every later layer.

**Observation 2.** The earlier the weight, the longer its chain. But the chains **share their last part**. If we start from the output, we compute that shared part once and reuse it.

> **Say it at the oral.** Backpropagation is the chain rule plus memory. It goes from the output to the input, so every intermediate derivative is computed once and reused by all the earlier layers.

---
## 4. A toy example by hand (slides 37–46)

A "network" with one unit per layer and unusual activations (sin, exp, cos):

$$f(x;\Theta)=\theta_0^{(4)}+\theta^{(4)}\cos\!\Big(\theta_0^{(3)}+\theta^{(3)}\exp\!\big(\theta_0^{(2)}+\theta^{(2)}\sin(\theta_0^{(1)}+\theta^{(1)}x)\big)\Big),\qquad\mathcal L_i=(f(x_i;\Theta)-y_i)^2$$

Writing $\partial\mathcal L_i/\partial\theta^{(1)}$ directly gives a huge formula where the same sub-expressions appear again and again (slide 39). Backpropagation avoids this.

**Step 1: forward pass.** Give a name to every intermediate value and store it:

!fig[40 0 0.35 1 0.85] The chain of intermediate quantities.

**Step 2: backward pass.** Start at the loss. Each line uses the result of the previous one:

$$\begin{aligned}
\frac{\partial\mathcal L_i}{\partial z^{(4)}}&=2(z^{(4)}-y_i)\\
\frac{\partial\mathcal L_i}{\partial a^{(3)}}&=\theta^{(4)}\,\frac{\partial\mathcal L_i}{\partial z^{(4)}}&\frac{\partial\mathcal L_i}{\partial z^{(3)}}&=-\sin(z^{(3)})\,\frac{\partial\mathcal L_i}{\partial a^{(3)}}\\
\frac{\partial\mathcal L_i}{\partial a^{(2)}}&=\theta^{(3)}\,\frac{\partial\mathcal L_i}{\partial z^{(3)}}&\frac{\partial\mathcal L_i}{\partial z^{(2)}}&=\exp(z^{(2)})\,\frac{\partial\mathcal L_i}{\partial a^{(2)}}\\
\frac{\partial\mathcal L_i}{\partial a^{(1)}}&=\theta^{(2)}\,\frac{\partial\mathcal L_i}{\partial z^{(2)}}&\frac{\partial\mathcal L_i}{\partial z^{(1)}}&=\cos(z^{(1)})\,\frac{\partial\mathcal L_i}{\partial a^{(1)}}
\end{aligned}$$

Don't memorize the lines. Memorize the **pattern**:

- going back through a **linear** step: multiply by the **weight** (left column)
- going back through an **activation**: multiply by its **derivative** (right column)

**Step 3: the parameters.** Since $z^{(\ell)}=\theta_0^{(\ell)}+\theta^{(\ell)}a^{(\ell-1)}$, for every layer

$$\frac{\partial\mathcal L_i}{\partial\theta^{(\ell)}}=\underbrace{a^{(\ell-1)}}_{\text{forward}}\cdot\underbrace{\frac{\partial\mathcal L_i}{\partial z^{(\ell)}}}_{\text{backward}},\qquad\frac{\partial\mathcal L_i}{\partial\theta_0^{(\ell)}}=\frac{\partial\mathcal L_i}{\partial z^{(\ell)}}$$

Lab 2 checks this example against autograd for the first weight:

```python
# [From Lab 2, section 0.1]
torch.manual_seed(0)
theta = torch.randn(4, requires_grad=True)    # θ(1), θ(2), θ(3), θ(4)
theta0 = torch.randn(4, requires_grad=True)   # θ0(1), θ0(2), θ0(3), θ0(4)
x, y = torch.tensor(1.2), torch.tensor(0.5)   # one training example

# Forward pass
z1 = theta0[0] + theta[0] * x;   a1 = torch.sin(z1)
z2 = theta0[1] + theta[1] * a1;  a2 = torch.exp(z2)
z3 = theta0[2] + theta[2] * a2;  a3 = torch.cos(z3)
f = theta0[3] + theta[3] * a3                  # linear output layer
loss = (f - y) ** 2

loss.backward()                                # backward pass: autograd fills .grad

with torch.no_grad():
    local_derivatives = {
        "∂L/∂f     = 2 (f − y)": 2 * (f - y),
        "∂f/∂a3    = θ(4)":      theta[3],
        "∂a3/∂z3   = −sin(z3)":  -torch.sin(z3),
        "∂z3/∂a2   = θ(3)":      theta[2],
        "∂a2/∂z2   = exp(z2)":   torch.exp(z2),
        "∂z2/∂a1   = θ(2)":      theta[1],
        "∂a1/∂z1   = cos(z1)":   torch.cos(z1),
        "∂z1/∂θ(1) = x":         x,
    }
    product = torch.tensor(1.0)
    for name, value in local_derivatives.items():
        product = product * value
        print(f"{name:26s} {value.item():+.4f}")
print(f"\nproduct of the local derivatives: {product.item():+.6f}")
print(f"autograd (theta.grad[0]):         {theta.grad[0].item():+.6f}")
```

**Look at the product.** The gradient of the first layer has one factor per layer. If the factors are mostly below 1 it vanishes with depth; if mostly above 1 it explodes. This single fact explains ReLU, careful initialization, batch normalization (Lecture 6), ResNet (Lecture 8) and LSTM (Lecture 10).

---
## 5. Matrix form

### 5.1 The convention for derivatives (slides 48–50)

**The derivative has the shape of the quantity we differentiate with respect to.** So $\partial\mathcal L/\partial\Theta$ has the same shape as $\Theta$, and $\Theta\leftarrow\Theta-\eta\,\partial\mathcal L/\partial\Theta$ works directly.

For a vector with respect to a vector, rows index the **input** and columns the **output**: entry $(i,j)$ of $\dfrac{\partial\mathbf f}{\partial\mathbf a}$ is $\dfrac{\partial f_j}{\partial a_i}$. (Many books use the opposite convention. The final results are the same, only the transposes move.)

**Where the transpose comes from.** For $\mathbf z=\boldsymbol\theta_0+\Theta\mathbf a$, unit $j$ is $z_j=\theta_{0,j}+\sum_k\theta_{j,k}a_k$, so $\partial z_j/\partial a_k=\theta_{j,k}$. In our convention this goes in row $k$, column $j$. Rows and columns are swapped, hence

$$\frac{\partial\mathbf z}{\partial\mathbf a}=\Theta^\top,\qquad\frac{\partial\mathbf z}{\partial\boldsymbol\theta_0}=I$$

**Intuition for $\Theta^\top$.** Forward, unit $k$ sends its value to all the units $j$ through the weights $\theta_{j,k}$. Backward, it **collects** the error from all those units through the **same connections**, walked in reverse. Summing over $j$ is the "sum over paths".

### 5.2 Back through a linear layer and an activation (slides 52–55)

$$\frac{\partial\mathcal L_i}{\partial\mathbf z^{(3)}}=\underbrace{\frac{\partial\mathbf a^{(3)}}{\partial\mathbf z^{(3)}}}_{\text{activation}}\ \underbrace{\Theta^{(4)\top}}_{\text{linear}}\ \underbrace{\frac{\partial\mathcal L_i}{\partial\mathbf z^{(4)}}}_{\text{already computed}}$$

The activation works on each element separately: $a_j$ depends only on $z_j$. So its Jacobian is **diagonal**, and multiplying by a diagonal matrix is the same as an element-wise product, which costs $n$ operations instead of $n^2$:

$$\frac{\partial\mathcal L_i}{\partial\mathbf z^{(3)}}=h'(\mathbf z^{(3)})\odot\Big(\Theta^{(4)\top}\frac{\partial\mathcal L_i}{\partial\mathbf z^{(4)}}\Big),\qquad\text{for ReLU: }h'(\mathbf z)=\mathbb I[\mathbf z>0]$$

$\mathbb I[\cdot]$ is the indicator function: 1 where the condition is true, 0 elsewhere.

!fig[54 0 0.28 1 0.95] Units 2 and 4 were inactive (z < 0), so their gradient is blocked whatever arrives from layer 4.

**For ReLU, the backward pass is a mask.** Units that were active let the signal through unchanged. Units that were off block it completely (this is also why dead units stay dead).

### 5.3 The gradients of the parameters (slide 56)

$$\frac{\partial\mathcal L_i}{\partial\boldsymbol\theta_0^{(\ell)}}=\boldsymbol\delta^{(\ell)},\qquad\underbrace{\frac{\partial\mathcal L_i}{\partial\Theta^{(\ell)}}}_{n_\ell\times n_{\ell-1}}=\underbrace{\boldsymbol\delta^{(\ell)}}_{n_\ell\times1}\ \underbrace{\mathbf a^{(\ell-1)\top}}_{1\times n_{\ell-1}}$$

It is an **outer product**. For one weight, from unit $k$ to unit $j$:

$$\frac{\partial\mathcal L_i}{\partial\theta_{j,k}^{(\ell)}}=\delta_j^{(\ell)}\,a_k^{(\ell-1)}=\text{(error at the output of the connection)}\times\text{(activation at its input)}$$

For a mini-batch, sum (or average) over the examples.

---
### 5.4 The whole algorithm (slides 57–58)

!fig[57 0 0.3 1 0.82] Backpropagation for one example.

In words:

1. **Forward**, for $\ell=1\dots L$: $\ \mathbf z^{(\ell)}=\boldsymbol\theta_0^{(\ell)}+\Theta^{(\ell)}\mathbf a^{(\ell-1)}$, $\ \mathbf a^{(\ell)}=h(\mathbf z^{(\ell)})$. Store everything.
2. **Start**: $\boldsymbol\delta^{(L)}=\partial\mathcal L_i/\partial\mathbf z^{(L)}$. With MSE or softmax + cross-entropy this is just proportional to $\hat{\mathbf y}-\mathbf y$.
3. **Backward**, for $\ell=L\dots1$: write down the two parameter gradients, then move the signal one layer back:

$$\boxed{\boldsymbol\delta^{(\ell-1)}=h'(\mathbf z^{(\ell-1)})\odot\big(\Theta^{(\ell)\top}\boldsymbol\delta^{(\ell)}\big)}$$

The error signal $\boldsymbol\delta$ is the **only** thing passed between layers.

!fig[58 0 0.3 1 0.85] Same chain in both directions: values forward, derivatives backward.

Here is the algorithm in a few lines, with no autograd:

```python
# [Written for these notes: backpropagation from scratch, checked against autograd]
torch.manual_seed(1)
sizes = [3, 4, 4, 4, 2]                                        # the network of slide 51: L = 4
W = [torch.randn(sizes[l+1], sizes[l], requires_grad=True) for l in range(4)]
b = [torch.randn(sizes[l+1], requires_grad=True) for l in range(4)]
x, y = torch.randn(3), torch.randn(2)

def forward(x):
    a, zs = [x], []
    for l in range(4):
        zs.append(b[l] + W[l] @ a[-1])
        a.append(zs[-1].clamp(min=0) if l < 3 else zs[-1])     # ReLU, and a linear output layer
    return zs, a

with torch.no_grad():
    zs, a = forward(x)                                         # 1. forward: store everything
    delta = 2 * (zs[-1] - y)                                   # 2. start: gradient of the squared error
    gW, gb = [None] * 4, [None] * 4
    for l in reversed(range(4)):                               # 3. backward
        gb[l], gW[l] = delta, torch.outer(delta, a[l])         #    parameter gradients
        if l > 0:
            delta = (zs[l-1] > 0) * (W[l].T @ delta)           #    one layer back

loss = ((forward(x)[0][-1] - y) ** 2).sum(); loss.backward()   # the same thing with autograd
for l in range(4):
    same = torch.allclose(gW[l], W[l].grad) and torch.allclose(gb[l], b[l].grad)
    print(f"layer {l+1}: weights {tuple(gW[l].shape)}  same as autograd: {same}")
```

### 5.5 Pros, cons and frameworks (slides 59–60)

| | |
|---|---|
| **+ Efficient** | Only matrix products, plus a threshold for ReLU |
| **− Memory hungry** | All the forward values must be stored. This is why training needs much more memory than inference |
| **− Sequential** | Examples run in parallel, but layer $\ell$ must wait for layer $\ell+1$ |

**Autodiff.** In PyTorch each operation knows its own local derivative. The forward pass records a *computational graph*, and `loss.backward()` walks it in reverse. Any model made of differentiable operations works, whatever its shape.

**A classic bug:** PyTorch **adds** new gradients to `.grad`. Without `optimizer.zero_grad()` the gradients of old steps accumulate.

```python
# [From Lab 1, section 2.3]
w = torch.tensor(1.5, requires_grad=True)
for i in range(2):
    L = (w * 3.0 + 0.5 - 4.0) ** 2
    L.backward()
    print(f"after backward #{i + 1}: w.grad = {w.grad.item()}")
w.grad.zero_()
print("after zeroing:", w.grad.item())
```

---
## 6. Paper: the forward-forward algorithm (2022, slides 61–70)

*Hinton, "The Forward-Forward Algorithm: Some Preliminary Investigations", [arXiv:2212.13345](https://arxiv.org/abs/2212.13345)*

**The problem.** Backpropagation works very well, but:

- It is **implausible in the brain**. There is no convincing evidence that the cortex propagates error derivatives or stores activities for a backward pass, and the top-down connections do not mirror the bottom-up ones.
- Learning must **stop the flow of input** to run the backward pass. The brain receives a continuous stream.
- It needs **full knowledge of the forward computation**. If one step is an unknown black box, the chain rule breaks.

**The idea.** Replace forward + backward with **two forward passes** that have opposite objectives:

| Pass | Data | Objective in every layer |
|---|---|---|
| Positive | real data (image + **correct** label) | **increase** the goodness |
| Negative | negative data (image + **wrong** label) | **decrease** the goodness |

!fig[66 0.406 0.120 1.000 0.900] In the supervised version, the label is written in the first pixels. A digit with the wrong label is negative data.

**Goodness of a layer** = sum of its squared activities. A logistic function turns it into a probability, with a threshold $\kappa$:

$$G(\mathbf x)=\sum_ja_j^2,\qquad p(\text{positive}\mid\mathbf x)=\sigma\big(G(\mathbf x)-\kappa\big)$$

$$\mathcal L_{\text{layer}}=-\log\sigma\big(G(\mathbf x^+)-\kappa\big)-\log\big(1-\sigma(G(\mathbf x^-)-\kappa)\big)$$

This is the **binary cross-entropy** of Lecture 4, where the question is "is this input real?". Every layer has its **own local loss**, so no gradient travels between layers.

**Why normalize between layers?** (Not on the slides, but a natural follow-up question.) If layer 1 already gives large activities to positive data, layer 2 could just look at the *length* of its input and learn nothing. So each layer **normalizes the length** of its vector before passing it on. The length decides the goodness of this layer; only the *direction* goes to the next.

**How do you classify?** Try each label with the image, add up the goodness of the layers (all but the first), and choose the label with the highest total.

**Advantages:** it pairs naturally with self-supervised learning (negatives can be generated, for example by masking), and it does not need a differentiable or even a known forward pass.

**Results.** On MNIST: about 1.36% test error, close to the 1.4% typical of backpropagation, but with about 60 epochs instead of 20. On CIFAR-10: 41–46% test error, against 37–39% for backpropagation.

**Limits.** Hinton himself writes that it is somewhat slower, does not generalize quite as well on several problems, and is **unlikely to replace backpropagation** when power is not an issue. He sees it as a model of learning in the cortex, and as a way to use very low-power analog hardware.

> **Say it at the oral.** Forward-forward replaces the backward pass with a second forward pass on negative data. Each layer has a local objective: high goodness for real data, low for negative data.

```python
# [Written for these notes: forward-forward on a tiny problem (two rings), no gradient between layers]
torch.manual_seed(0)
def rings(n):                                       # class 0: inner ring, class 1: outer ring
    c = torch.randint(0, 2, (n,)); r = 0.6 + 0.8 * c + 0.1 * torch.randn(n); t = 6.283 * torch.rand(n)
    return torch.stack([r * t.cos(), r * t.sin()], 1), c
with_label = lambda x, c: torch.cat([x, 2 * F.one_hot(c, 2).float()], 1)      # the label is part of the input
norm = lambda a: a / (a.norm(dim=1, keepdim=True) + 1e-6)

layers = [nn.Linear(4, 128), nn.Linear(128, 128)]
opts = [torch.optim.Adam(l.parameters(), lr=0.01) for l in layers]
kappa = 2.0
for step in range(800):
    x, c = rings(256)
    pos, neg = with_label(x, c), with_label(x, 1 - c)              # correct label, wrong label
    for l, opt in zip(layers, opts):
        a_pos, a_neg = F.relu(l(pos)), F.relu(l(neg))
        g_pos, g_neg = a_pos.pow(2).sum(1), a_neg.pow(2).sum(1)    # goodness
        loss = F.softplus(-(g_pos - kappa)).mean() + F.softplus(g_neg - kappa).mean()   # the layer's own loss
        opt.zero_grad(); loss.backward(); opt.step()
        pos, neg = norm(a_pos).detach(), norm(a_neg).detach()      # detach: nothing flows back to earlier layers

x, c = rings(2000)
scores = []
with torch.no_grad():
    for lab in (0, 1):                                             # try both labels, keep the higher goodness
        a, g = with_label(x, torch.full_like(c, lab)), 0
        for l in layers:
            h = F.relu(l(a)); g = g + h.pow(2).sum(1); a = norm(h)
        scores.append(g)
print(f"test accuracy without any backward pass between layers: {(torch.stack(scores, 1).argmax(1) == c).float().mean():.1%}")
```

(With only two layers, this demo sums the goodness of both.)

---
## 7. Exam practice

<details><summary><b>1. What is the difference between backpropagation and gradient descent?</b></summary>

Backpropagation computes the gradient of the loss with respect to all the parameters. Gradient descent uses that gradient to update them. Backpropagation can be combined with any gradient-based optimizer.
</details>

<details><summary><b>2. Why can't we use the perceptron rule in a multi-layer network?</b></summary>

The rule needs the error of each unit, target minus output. The training data give a target only for the output units. For hidden units there is none. Backpropagation replaces it with the derivative of the loss with respect to the hidden activity.
</details>

<details><summary><b>3. Explain the backpropagation algorithm.</b></summary>

Forward pass: compute and store z and a of each layer. Compute δ at the output, the derivative of the loss with respect to the last z. Backward pass, from the last layer to the first: the bias gradient is δ, the weight gradient is the outer product δ · a(ℓ−1)ᵀ. Then move back: multiply by the transposed weights, then element-wise by h′(z).
</details>

<details><summary><b>4. Why is it efficient? What does it cost?</b></summary>

The derivatives of early layers share the last factors of the chain. Going backwards computes them once. One forward and one backward pass give all the derivatives, while perturbing weights would need one pass per weight. The cost is memory, because all the activations must be stored, and the backward pass is sequential across layers.
</details>

<details><summary><b>5. Where does the transpose of the weight matrix come from?</b></summary>

A unit in layer ℓ−1 influences all the units of layer ℓ. Its derivative is the sum over those units of weight × error signal. The sum runs over the rows of Θ instead of the columns, which is a product with Θᵀ: the same connections, walked in reverse.
</details>

<details><summary><b>6. What happens to the gradient at a ReLU?</b></summary>

It is multiplied by 1 if the unit was active and by 0 if it was not. So ReLU acts as a mask in the backward pass, decided by the forward pass.
</details>

<details><summary><b>7. Are local minima a problem? And saddle points?</b></summary>

Local minima exist but are usually good enough. In high dimensions saddle points are far more common, because a minimum requires all directions to curve up. Near a saddle the gradient is small and learning slows down. SGD noise helps to escape.
</details>

<details><summary><b>8. What is the vanishing gradient problem?</b></summary>

The gradient of an early layer is a product with a weight and an activation derivative for each later layer. If these are mostly smaller than 1, the product shrinks exponentially with depth and the first layers barely learn. If they are larger than 1 it explodes.
</details>

<details><summary><b>9. Describe forward-forward, its motivation and its limits.</b></summary>

Motivation: backprop is biologically implausible and needs a known, differentiable forward pass. It uses two forward passes, one on positive data that increases the goodness (sum of squared activities) of each layer, one on negative data that decreases it. Each layer has a local loss, and vectors are normalized between layers. It is competitive on small problems but slower and slightly worse, so it is not a replacement for backprop.
</details>

---
## Sources

**Books:** Goodfellow, Bengio & Courville, [*Deep Learning*](https://www.deeplearningbook.org), §6.5. Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 7 (origin of the toy example and the figures).

**Papers opened while writing:** [Forward-forward](https://arxiv.org/abs/2212.13345), [Saddle points](https://arxiv.org/abs/1406.2572).

**Cited as on the slides, not opened:** Rosenblatt 1958; McCulloch & Pitts 1943; Rumelhart, Hinton & Williams 1986.

**Code:** cells marked *From Lab 1/2* come from the course labs (D. Berasi). Cells marked *Written for these notes* do not.
