<!-- slides: Lec4_FF_NN.pdf -->
# Lecture 4: Feedforward neural networks

**How to use these notes.** They follow the order of the slides, and figures carry the slide number. Each formula has its symbols defined and the missing steps filled in. Grey **"Say it at the oral"** boxes give the one-sentence version. Practice questions are at the end.

**The story of the lecture in five lines**

1. Choosing a loss is not arbitrary: it follows from **maximum likelihood**. Gaussian noise gives MSE, a Bernoulli label gives cross-entropy.
2. Logistic regression is already a neural network with **one neuron**.
3. One neuron can only draw a straight boundary. Stacking layers **with a non-linearity** lets the network learn its own features, as XOR shows.
4. Training is gradient descent, so every choice (loss, output unit, activation) is judged by one question: **does a useful gradient survive?**
5. One hidden layer is enough in theory (universal approximation), but **depth** is more efficient in practice.

**Notation of the course**

| Symbol | Meaning |
|---|---|
| $\mathbf x_i,\ y_i$ | input and target of example $i$, with $i=1,\dots,N$ |
| $\hat y$ | output (prediction) of the model |
| $\Theta$; $\boldsymbol\theta,\theta_0$ | all the parameters; the weights and the bias of one neuron |
| $\mathbf z^{(\ell)}$ | values of layer $\ell$ **before** the non-linearity (called *logits* in the last layer) |
| $\mathbf a^{(\ell)}=h(\mathbf z^{(\ell)})$ | values of layer $\ell$ **after** the non-linearity $h$ (*activations*) |
| $\mathcal L$, $J$ | loss on one example, average loss on the dataset |
| $\eta$ | learning rate |

---
## 1. From linear models to neural networks

### 1.1 The maximum likelihood principle (slides 4–9)

!fig[4 0.38 0.2 1 0.8] Five observed points and two candidate Gaussians. Which one better explains the data?

We observed some data and we assume a family of distributions, $p_{\text{model}}(\mathbf x;\Theta)$. Each $\Theta$ is a different candidate explanation. **Maximum likelihood picks the $\Theta$ under which the data we actually saw was most probable.**

In the figure, the candidate that puts its mass where the points are gives them a higher probability, so it wins.

The formula is built in three steps, and each one has a reason:

**Step 1: a product.** The samples are i.i.d. (independent and identically distributed). Independent events multiply, so

$$\Theta_{ML}=\arg\max_\Theta\ p_{\text{model}}(X;\Theta)=\arg\max_\Theta\prod_{i=1}^N p_{\text{model}}(\mathbf x_i;\Theta)$$

**Step 2: a sum.** Multiplying thousands of numbers below 1 quickly rounds to 0 on a computer (*numerical underflow*). The logarithm turns the product into a sum. It is increasing, so the position of the maximum does not move:

$$\Theta_{ML}=\arg\max_\Theta\sum_{i=1}^N\log p_{\text{model}}(\mathbf x_i;\Theta)$$

**Step 3: an average.** Dividing by the constant $N$ does not move the maximum either:

$$\Theta_{ML}=\arg\max_\Theta\ \mathbb E_{\mathbf x\sim\hat p_{\text{data}}}\big[\log p_{\text{model}}(\mathbf x;\Theta)\big]$$

Here $\hat p_{\text{data}}$ is the *empirical distribution*: "pick one of the $N$ training points at random". This version matters because an average can be **estimated on a mini-batch**, which is what SGD does (Lecture 6).

> **Say it at the oral.** Maximum likelihood chooses the parameters that make the observed data most probable. The log turns a product into a sum without moving the maximum.

---
### 1.2 Example: the mean of a Gaussian (slide 10)

Model: $p(x;\mu)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$, with $\sigma^2$ known and $\mu$ unknown.

The log cancels the exponential, so what remains is a squared distance:

$$\sum_{i=1}^N\log p(x_i;\mu)=-\frac{1}{2\sigma^2}\sum_{i=1}^N(x_i-\mu)^2-\frac N2\log(2\pi\sigma^2)$$

Set the derivative with respect to $\mu$ to zero:

$$\frac1{\sigma^2}\sum_{i=1}^N(x_i-\mu)=0\ \Rightarrow\ \sum_i x_i=N\mu\ \Rightarrow\ \mu_{ML}=\frac1N\sum_{i=1}^N x_i$$

The best $\mu$ is the **sample mean**. Remember the pattern: *log of a Gaussian = minus a squared error*. It returns in the next section, and again for VAEs in Lecture 14.

### 1.3 Conditional maximum likelihood (slide 11)

In supervised learning we don't model the inputs. We model the **output given the input**:

$$\Theta_{ML}=\arg\max_\Theta\sum_{i=1}^N\log p(y_i\mid\mathbf x_i;\Theta)$$

This gives a recipe for building a loss: **(1)** choose a distribution for $y$ that suits the task, **(2)** let the network predict its parameter, **(3)** minimize the negative log-likelihood.

---
### 1.4 Linear regression: Gaussian noise gives MSE (slides 12–13)

!fig[12 0.4 0.02 1 1] The line is the predicted mean. The points scatter around it with Gaussian noise.

Assume the true output is the linear prediction plus Gaussian noise:

$$p(y\mid\mathbf x;\boldsymbol\theta)=\mathcal N(y;\hat y,\sigma^2),\qquad \hat y=\boldsymbol\theta^\top\mathbf x+\theta_0$$

This is the previous example with $\mu$ replaced by $\hat y$:

$$-\log p(y_i\mid\mathbf x_i;\boldsymbol\theta)=\underbrace{\frac1{2\sigma^2}(y_i-\hat y_i)^2}_{\text{depends on }\boldsymbol\theta}+\underbrace{\tfrac12\log(2\pi\sigma^2)}_{\text{constant}}$$

The constant and the positive factor $\frac1{2\sigma^2}$ do not change where the minimum is, so

$$\arg\min_{\boldsymbol\theta}-\sum_i\log p(y_i\mid\mathbf x_i;\boldsymbol\theta)=\arg\min_{\boldsymbol\theta}\frac1N\sum_i(y_i-\hat y_i)^2$$

> **Say it at the oral.** Least squares *is* maximum likelihood when the noise is Gaussian with fixed variance.

This also explains the weakness of MSE. A Gaussian considers points far from the mean nearly impossible, so a single outlier pulls the whole fit towards itself.

---
### 1.5 Logistic regression is a single neuron (slides 14–19, 25)

!fig[16 0.38 0.25 1 0.92] Logistic regression drawn as one neuron. The bias is the weight of a constant input equal to 1.

For a binary label we need a **probability**, but $z=\boldsymbol\theta^\top\mathbf x+\theta_0$ can be any real number. The **sigmoid** squashes it into $(0,1)$:

$$\hat y=p(y=1\mid\mathbf x;\boldsymbol\theta)=\sigma(z),\qquad\sigma(z)=\frac1{1+e^{-z}}$$

- $z=0$ gives $\hat y=0.5$, total uncertainty. The decision boundary is $\boldsymbol\theta^\top\mathbf x+\theta_0=0$, which is a **hyperplane**. The model is linear even though the sigmoid is not.
- The further a point is from the boundary, the more confident the prediction.

**The likelihood of one sample.** If $y_i=1$ the model gives probability $\hat y_i$. If $y_i=0$ it gives $1-\hat y_i$. The Bernoulli distribution writes both cases at once, because the exponent acts as a switch:

$$p(y_i\mid\mathbf x_i;\boldsymbol\theta)=\hat y_i^{\,y_i}(1-\hat y_i)^{1-y_i}$$

**Taking the log** and summing over the data:

$$\log p(Y\mid X;\boldsymbol\theta)=\sum_{i=1}^N\big[y_i\log\hat y_i+(1-y_i)\log(1-\hat y_i)\big]$$

Its negative is the **binary cross-entropy**. So cross-entropy is not an extra idea: it is maximum likelihood for a yes/no label.

**Solving it.** Unlike linear regression, there is **no closed-form solution**, because $\boldsymbol\theta$ is inside the sigmoid. But the loss is **convex**, so gradient descent cannot get trapped in a bad local minimum.

---
### 1.6 Gradient descent and its gradient (slides 20–24)

!fig[20 0.4 0 1 0.85] Steps are large where the curve is steep and shrink by themselves near the minimum, where the gradient goes to 0.

The gradient points in the direction where $J$ grows fastest, so we step the opposite way: $\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\nabla_{\boldsymbol\theta}J$, with the average loss $J(\boldsymbol\theta)=-\frac1N\sum_i\log p(y_i\mid\mathbf x_i;\boldsymbol\theta)$.

!fig[22 0 0.7 1 1] Forward pass (teal) computes values. Backward pass (orange) multiplies the local derivatives.

This picture is **backpropagation in miniature** (Lecture 5). The three local derivatives are:

| Piece | Local derivative |
|---|---|
| $z=\boldsymbol\theta^\top\mathbf x+\theta_0$ | $\partial z/\partial\boldsymbol\theta=\mathbf x$ |
| $\hat y=\sigma(z)$ | $\partial\hat y/\partial z=\sigma(z)(1-\sigma(z))=\hat y(1-\hat y)$ |
| $\log p=y\log\hat y+(1-y)\log(1-\hat y)$ | $\partial\log p/\partial\hat y=\dfrac y{\hat y}-\dfrac{1-y}{1-\hat y}$ |

*Why $\sigma'=\sigma(1-\sigma)$:* differentiate $(1+e^{-z})^{-1}$ to get $\dfrac{e^{-z}}{(1+e^{-z})^2}=\dfrac1{1+e^{-z}}\cdot\dfrac{e^{-z}}{1+e^{-z}}=\sigma(z)\,(1-\sigma(z))$.

Multiply them, and the factor $\hat y(1-\hat y)$ cancels the denominators:

$$\nabla_{\boldsymbol\theta}\log p=\Big(\frac y{\hat y}-\frac{1-y}{1-\hat y}\Big)\hat y(1-\hat y)\,\mathbf x=\big(y(1-\hat y)-(1-y)\hat y\big)\mathbf x=\underbrace{(y-\hat y)}_{\text{prediction error}}\ \underbrace{\mathbf x}_{\text{input}}$$

The update rule is therefore

$$\boldsymbol\theta\leftarrow\boldsymbol\theta+\frac\eta N\sum_{i=1}^N(y_i-\hat y_i)\,\mathbf x_i,\qquad\theta_0\leftarrow\theta_0+\frac\eta N\sum_{i=1}^N(y_i-\hat y_i)$$

**Why the sign is $+$:** $J$ is *minus* the log-likelihood, and the two minus signs cancel.

> **Say it at the oral.** The gradient is *error × input*. A correct, confident prediction changes nothing. A wrong one moves the weights in proportion to how wrong it was.

Let's check the formula against PyTorch's automatic differentiation:

```python
# [Written for these notes]
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, matplotlib.pyplot as plt, math
torch.manual_seed(0)

X = torch.randn(8, 3)                       # N = 8 examples, 3 features
y = torch.randint(0, 2, (8,)).float()       # binary labels
theta  = torch.randn(3, requires_grad=True)
theta0 = torch.zeros(1, requires_grad=True)

y_hat = torch.sigmoid(X @ theta + theta0)
J = -(y * y_hat.log() + (1 - y) * (1 - y_hat).log()).mean()   # binary cross-entropy
J.backward()

by_hand = -((y - y_hat)[:, None] * X).mean(0)                 # minus (error x input), averaged
print("autograd:", theta.grad.numpy().round(4))
print("by hand :", by_hand.detach().numpy().round(4))
```

---
### 1.7 The training loop (Lab 1, section 3)

The same idea in code, for linear regression. First with every step visible, then as you normally write it in PyTorch. The five lines of the second loop are the same for every model in the course.

```python
# [From Lab 1, sections 3 - 3.2]
torch.manual_seed(0)
X = torch.rand(100, 1) * 10
y = 2.5 * X + 1.0 + torch.randn(100, 1) * 2      # y = 2.5 x + 1 + Gaussian noise

# Version 1: only tensors and autograd
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
lr = 0.01
for step in range(1000):
    y_hat = X * w + b                     # forward
    loss = ((y_hat - y) ** 2).mean()      # mean squared error
    loss.backward()                       # gradients
    with torch.no_grad():                 # update
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad.zero_(); b.grad.zero_()        # gradients accumulate, so reset them
print(f"from scratch: w = {w.item():.2f}, b = {b.item():.2f}   (true: 2.5, 1.0)")

# Version 2: the PyTorch way
model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
for step in range(1000):
    optimizer.zero_grad()           # 1. reset gradients
    y_hat = model(X)                # 2. forward
    loss = loss_fn(y_hat, y)        # 3. loss
    loss.backward()                 # 4. backward
    optimizer.step()                # 5. update
print(f"torch.nn    : w = {model.weight.item():.2f}, b = {model.bias.item():.2f}")
```

---
## 2. Feedforward networks

### 2.1 Definition (slides 27–29)

!fig[28 0.4 0.03 1 0.92] A network as a composition of functions, one per layer.

A feedforward network defines a mapping $\hat{\mathbf y}=f(\mathbf x;\Theta)$ built as a **composition of simpler functions**:

$$f(\mathbf x;\Theta)=f^{(3)}\big(f^{(2)}(f^{(1)}(\mathbf x))\big),\qquad \mathbf a^{(\ell)}=f^{(\ell)}(\mathbf a^{(\ell-1)}),\quad\mathbf a^{(0)}=\mathbf x$$

- **Feedforward**: information only moves from input to output. The graph is *acyclic*. With feedback connections it would be a *recurrent* network (Lecture 10).
- **Network**: many functions chained together.
- **Neural**: loosely inspired by neurons. Each unit takes a weighted sum of its inputs and "fires" through a non-linearity.
- **Depth** $L$: the number of layers with parameters. The input does not count. The figure has $L=3$: two hidden layers and the output layer.
- **Width**: the number of units in a layer.
- **Hidden** layers: the training data says what the *output* should be, but never what these layers should compute. The network must decide that by itself.

### 2.2 What one layer computes, and its shapes (slide 30)

!fig[30 0 0.28 1 1] Matrix shapes for one example and for a mini-batch, and the parameter count.

For one example, with $n_{\ell-1}$ inputs and $n_\ell$ units:

$$\underbrace{\mathbf z^{(\ell)}}_{n_\ell\times1}=\underbrace{\Theta^{(\ell)}}_{n_\ell\times n_{\ell-1}}\underbrace{\mathbf a^{(\ell-1)}}_{n_{\ell-1}\times1}+\underbrace{\boldsymbol\theta_0^{(\ell)}}_{n_\ell\times1}$$

Row $j$ of $\Theta^{(\ell)}$ holds the weights of unit $j$. So **each row is one neuron**, and $\theta^{(\ell)}_{j,i}$ is the weight *into* $j$ *from* $i$.

For a mini-batch of $B$ examples, each example becomes a **row**, so everything is transposed: $Z^{(\ell)}=A^{(\ell-1)}\Theta^{(\ell)\top}+\mathbf 1_B\boldsymbol\theta_0^{(\ell)\top}$. The vector $\mathbf 1_B$ just copies the bias for each example. One matrix product handles the whole batch, which is why GPUs help.

**Counting parameters** (a common quick question). Each unit has one weight per input plus one bias:

$$|\Theta|=\sum_{\ell=1}^L n_\ell\,(n_{\ell-1}+1)$$

For $784\to256\to10$: $256\cdot785+10\cdot257=200{,}960+2{,}570=203{,}530$.

```python
# [Written for these notes]
net = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10))
for name, p in net.named_parameters():
    print(f"{name:9s} shape {str(tuple(p.shape)):11s} -> {p.numel():7,d} parameters")
print("total:", f"{sum(p.numel() for p in net.parameters()):,}")
```

---
### 2.3 How do we go beyond linear models? (slides 31–36)

**Linear models** are easy to optimize (convex, or even closed form), but they **cannot capture interactions between inputs**. In $\theta_1x_1+\theta_2x_2$ the effect of $x_1$ is always the same, whatever the value of $x_2$.

The fix is to keep the linear model and change its input: $\hat y=\boldsymbol\theta^\top\phi(\mathbf x)+\theta_0$. Where does the feature map $\phi$ come from?

!fig[34 0.5 0.3 1 0.95] A good feature map makes a curved boundary flat.

| Option | Idea | Good | Bad |
|---|---|---|---|
| **1. Generic $\phi$** | Very high-dimensional map, e.g. the RBF kernel | Enough capacity to fit any training set | Only assumes "nearby points behave alike", so it generalizes poorly on targets that vary a lot |
| **2. Engineered $\phi$** | Experts design it (SIFT, HOG) | Works with little data, encodes domain knowledge | Decades of effort per task, and it stays fixed |
| **3. Learned $\phi$** | $\hat y=\boldsymbol\theta^\top\phi(\mathbf x;\Theta)$, with $\phi$ = the hidden layers | Generic *and* adapted to the data | The problem is **no longer convex** |

Deep learning is option 3. We give up convexity, and in exchange the human effort moves from designing features to designing **architectures**.

> **Say it at the oral.** The hidden layers learn a representation $\phi(\mathbf x)$, and the last layer is just a linear model on top of it.

---
### 2.4 XOR: the smallest problem that needs a hidden layer (slides 37–44)

!fig[38 0.08 0.3 0.8 0.95] XOR is 1 only when exactly one input is 1. No single straight line separates filled from empty circles.

**Why a linear model fails.** Suppose $\theta_1x_1+\theta_2x_2+\theta_0>0$ exactly when XOR is 1. The four points require:

- $(0,0)\to0$: $\theta_0\le0$
- $(1,0)\to1$: $\theta_1+\theta_0>0$
- $(0,1)\to1$: $\theta_2+\theta_0>0$
- $(1,1)\to0$: $\theta_1+\theta_2+\theta_0\le0$

Adding the two middle lines gives $\theta_1+\theta_2+2\theta_0>0$, so $\theta_1+\theta_2+\theta_0>-\theta_0\ge0$. That contradicts the last line, so no such weights exist.

**Why a hidden layer alone is not enough.** If the hidden layer is linear too, the composition is still linear: $\Theta^{(2)}(\Theta^{(1)}\mathbf x)=(\Theta^{(2)}\Theta^{(1)})\mathbf x$. We need a **non-linearity** in between:

!fig[41 0 0.3 1 0.95] The XOR network: two inputs, two ReLU hidden units, one linear output.

$$f(\mathbf x;\Theta)=\boldsymbol\theta^{(2)\top}\max\{0,\ \Theta^{(1)}\mathbf x+\boldsymbol\theta_0^{(1)}\}+\theta_0^{(2)}$$

**The solution on the slides**, with

$$\Theta^{(1)}=\begin{bmatrix}1&1\\1&1\end{bmatrix},\quad\boldsymbol\theta_0^{(1)}=\begin{bmatrix}0\\-1\end{bmatrix},\quad\boldsymbol\theta^{(2)}=\begin{bmatrix}1\\-2\end{bmatrix},\quad\theta_0^{(2)}=0$$

It is easier to remember by meaning. Let $s=x_1+x_2$, the number of active inputs:

- unit 1 computes $a_1=\max(0,s)$, which **counts the ones**: 0, 1, 1, 2
- unit 2 computes $a_2=\max(0,s-1)$, which **fires only when both are on**: 0, 0, 0, 1
- the output is $a_1-2a_2$: "count the ones, then cancel the case where both are on" → 0, 1, 1, 0 ✓

**Geometrically**, the points $(0,1)$ and $(1,0)$ both land on $\mathbf a=(1,0)$. The hidden layer folded the space, and now one line is enough:

```python
# [Written for these notes: the hand-made solution of slides 42-43]
X = torch.tensor([[0., 0], [0, 1], [1, 0], [1, 1]])       # one example per row
T1, b1 = torch.tensor([[1., 1], [1, 1]]), torch.tensor([0., -1])
t2, b2 = torch.tensor([1., -2]), 0.

Z = X @ T1.T + b1          # steps 1-2: linear layer and bias
A = Z.clamp(min=0)         # step 3: ReLU
y_hat = A @ t2 + b2        # step 4: output layer
print("A =\n", A.numpy(), "\noutput =", y_hat.numpy())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
col = ["tab:gray", "tab:orange", "tab:orange", "tab:gray"]
ax1.scatter(*X.T, c=col, s=140); ax1.set_title("input space: not linearly separable")
ax1.set_xlabel("$x_1$"); ax1.set_ylabel("$x_2$")
ax2.scatter(*A.T, c=col, s=140); ax2.set_title("hidden space: one line is enough")
u = np.linspace(-.2, 2.2, 10); ax2.plot(u, (u - .5) / 2, "--", c="teal")   # a1 - 2 a2 = 0.5
ax2.set_xlabel("$a_1$ (counts the ones)"); ax2.set_ylabel("$a_2$ (both on)")
plt.tight_layout(); plt.show()
```

These weights were chosen by hand, to show that the architecture *can represent* XOR. In general we **learn** them with gradient descent.

---
### 2.5 What more layers can draw (slides 45–46)

!fig[46 0 0.39 1 1] One layer: a half-space. Two layers: a convex region. Three layers: any region.

The intuition, with units that answer yes/no:

- **One layer**: one unit cuts the plane with a line, giving a half-space.
- **Two layers**: an output unit can compute the **AND** of several half-spaces. Their intersection is a **convex** region.
- **Three layers**: another layer computes the **OR** of several convex regions, which can have any shape, even with separate pieces.

This is a *constructive* picture, not a hard limit. A two-layer network can also produce non-convex regions (XOR above is one), and with enough units it can approximate any shape (section 5.1).

### 2.6 See it happen: three spirals (Lab 1, sections 4–4.3)

Three models on the same data: a linear one, three linear layers **without** activation, and the same layers **with** ReLU.

```python
# [From Lab 1, section 4: data and models; plotting shortened for these notes]
def make_spirals(n_per_class=300, n_classes=3, noise=0.15, seed=0):
    g = torch.Generator().manual_seed(seed)
    X, y = [], []
    for c in range(n_classes):
        r = torch.linspace(0.1, 1, n_per_class)
        theta = torch.linspace(0, 4, n_per_class) + c * 2 * math.pi / n_classes \
                + torch.randn(n_per_class, generator=g) * noise
        X.append(torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1))
        y.append(torch.full((n_per_class,), c))
    return torch.cat(X), torch.cat(y)

def train(model, X, y, lr=0.01, steps=500):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for step in range(steps + 1):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()

def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(dim=1) == y).float().mean().item()

def plot_decision_regions(model, X, y, ax, title=""):
    xs, ys = torch.meshgrid(torch.linspace(-1.3, 1.3, 250), torch.linspace(-1.3, 1.3, 250), indexing="xy")
    with torch.no_grad():
        pred = model(torch.stack([xs.flatten(), ys.flatten()], dim=1)).argmax(dim=1).reshape(xs.shape)
    ax.contourf(xs, ys, pred, levels=[-0.5, 0.5, 1.5, 2.5], colors=["#c6dbef", "#fdd0a2", "#c7e9c0"])
    ax.scatter(*X.T, c=np.array(["tab:blue", "tab:orange", "tab:green"])[y], s=5)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10)

X, y = make_spirals()
torch.manual_seed(0)
models = {
    "linear": nn.Linear(2, 3),
    "3 linear layers, no activation": nn.Sequential(nn.Linear(2, 64), nn.Linear(64, 64), nn.Linear(64, 3)),
    "same layers + ReLU": nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3)),
}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (name, m) in zip(axes, models.items()):
    train(m, X, y)
    plot_decision_regions(m, X, y, ax, f"{name}: {accuracy(m, X, y):.0%}")
plt.show()
```

**Depth without non-linearity adds nothing.** The middle model has far more parameters than the first, but it can still only draw straight boundaries.

### 2.7 Training: what changes compared with linear models (slides 47–49)

We want $f(\mathbf x;\Theta)\approx f^*(\mathbf x)$, where $f^*$ is unknown and we only have noisy examples of it. Training is still gradient descent on a cost, but the non-linearities make the cost **non-convex**. So there is no guarantee of reaching the global minimum, and the result depends on the initialization.

Six choices define a model: **cost function, output form, activation functions, architecture, optimizer, regularizer**. The first four are the rest of this lecture. Optimizers are in Lecture 6 and regularizers in Lecture 7.

---
## 3. Cost functions and output units

!fig[51 0.4 0.15 1 0.75] The cost compares outputs with targets. Its gradient drives every weight in the network.

A cost function has two jobs: **measure** the error, and **provide a useful gradient**. The second is the one that gets overlooked.

### 3.1 Cross-entropy for classification (slides 53–54, 56)

$$\mathcal L(\mathbf y,\hat{\mathbf y})=-\sum_{k=1}^K y_k\log\hat y_k\qquad\text{(categorical)}$$

$$\mathcal L(y,\hat y)=-\big(y\log\hat y+(1-y)\log(1-\hat y)\big)\qquad\text{(binary)}$$

$y_k$ is the true probability of class $k$, $\hat y_k$ the predicted one, $K$ the number of classes. The binary formula is the categorical one with $K=2$ and $\hat y_2=1-\hat y$.

With a *one-hot* target (1 for the right class, 0 elsewhere) only **one term survives**: $\mathcal L=-\log\hat y_{\text{correct}}$. The loss asks a single question: *how much probability did you give to the right answer?*

!fig[56 0 0.3 1 0.95] The network gives 0.8 to "cat", the correct class, so the loss is −log 0.8 ≈ 0.22.

| $\hat y_{\text{correct}}$ | 1 | 0.8 | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|---|
| loss | 0 | 0.22 | 0.69 | 2.30 | 4.61 |

Being confidently wrong is punished without limit. The formula needs **probabilities** (the red note on the slides), which is why the output layer must be a softmax or a sigmoid.

---
### 3.2 Why cross-entropy and not MSE? (slide 55)

**This is a classic oral question.** Take a sigmoid output $\hat y=\sigma(z)$ and compare how the two losses push on $z$:

$$\text{MSE:}\quad\frac{\partial}{\partial z}\tfrac12(\hat y-y)^2=(\hat y-y)\,\underbrace{\sigma(z)(1-\sigma(z))}_{\sigma'(z)\ \to\ 0\text{ when saturated}}$$

$$\text{Cross-entropy:}\quad\frac{\partial}{\partial z}\big[-y\log\hat y-(1-y)\log(1-\hat y)\big]=\hat y-y$$

Example: the true label is $y=0$ but the network says $z=10$, so $\hat y\approx1$. It is completely wrong and very sure of it.

- **MSE**: the gradient is $\approx1\times0.00005$. Almost nothing, so the network **learns slowest exactly when it is most wrong**.
- **Cross-entropy**: the gradient is $\approx1$. The log in the loss undoes the exponential in the sigmoid, so $\sigma'$ cancels.

```python
# [Written for these notes]
z = torch.linspace(-10, 10, 400, requires_grad=True)
y0 = torch.zeros_like(z)                                   # the true label is 0
g_mse, = torch.autograd.grad((0.5 * (torch.sigmoid(z) - y0) ** 2).sum(), z)
g_ce,  = torch.autograd.grad(F.binary_cross_entropy_with_logits(z, y0, reduction="sum"), z)

plt.figure(figsize=(6.5, 3.2))
plt.plot(z.detach(), g_mse, label="MSE", c="tab:orange"); plt.plot(z.detach(), g_ce, label="cross-entropy", c="teal")
plt.xlabel("logit z   (right = more and more wrong, since y = 0)"); plt.ylabel("gradient w.r.t. z")
plt.legend(); plt.title("How hard each loss pushes back"); plt.show()
```

> **Say it at the oral.** With a sigmoid or softmax output, the gradient of MSE contains σ′(z), which vanishes when the unit saturates. Cross-entropy cancels that factor and leaves *prediction − target*.

---
### 3.3 Regression losses (slides 57–60)

!fig[57 0 0.28 1 0.95] The three losses as functions of the error.

Let $e=y-\hat y$ be the error.

| Loss | Formula | Gradient w.r.t. the error | Best when |
|---|---|---|---|
| **MSE** | $e^2$ | $2e$: grows with the error | Errors are Gaussian, no outliers. It estimates the **mean** |
| **MAE** | $\lvert e\rvert$ | $\pm1$: constant, undefined at 0 | There are outliers. It estimates the **median** |
| **Huber** | $\tfrac12e^2$ if $\lvert e\rvert\le\delta$, otherwise $\delta(\lvert e\rvert-\tfrac12\delta)$ | $e$, then $\pm\delta$ | You want both properties |

- **MSE**: an error of 10 costs 100 times more than an error of 1, so outliers dominate. Its gradient shrinks near the minimum, so it converges smoothly.
- **MAE**: one bad label has limited influence. But the gradient keeps the same size near the minimum, so with a fixed learning rate it bounces around the solution.
- **Huber**: quadratic near zero (smooth convergence), linear far away (robust). The term $-\frac12\delta$ is there so that the two pieces **join** at $\lvert e\rvert=\delta$ with the same value ($\frac12\delta^2$) and the same slope ($\delta$). The price is one extra hyperparameter.

---
### 3.4 Paper: SimCLR, learning without labels (2020, slides 62–67)

*Chen, Kornblith, Norouzi, Hinton, "A Simple Framework for Contrastive Learning of Visual Representations", ICML 2020, [arXiv:2002.05709](https://arxiv.org/abs/2002.05709)*

**Why it is in this section:** it shows that changing the *loss* can remove the need for labels.

**The problem.** Labels are expensive, but unlabelled images are nearly free. Can we learn good features without labels? Earlier contrastive methods needed special architectures or a *memory bank* (a store of past features).

**The idea.** Two random augmentations of the **same** image should have **similar** representations. Those of **different** images should not.

!fig[64 0.2 0.34 0.8 1] Two augmented views of one image go through the same networks, and their outputs are pulled together.

| Block in the figure | What it is | Why it is there |
|---|---|---|
| $t,t'\sim\mathcal T$ | Two random augmentations | They create the "positive pair" for free, with no label |
| $f(\cdot)$, giving $\mathbf h$ | Encoder (a ResNet) | Produces the representation **we keep** |
| $g(\cdot)$, giving $\mathbf z$ | Projection head (small MLP) | Used only for the loss, **then thrown away** |

**The loss (InfoNCE, called NT-Xent in the paper).**

!fig[65 0.3 0.51 0.66 0.92] The positive is pulled towards the anchor, the negatives are pushed away.

$$\mathcal L=-\log\frac{\exp\big(\mathrm{sim}(g(\mathbf x),g(\mathbf x^+))/\tau\big)}{\exp\big(\mathrm{sim}(g(\mathbf x),g(\mathbf x^+))/\tau\big)+\sum_{m=1}^M\exp\big(\mathrm{sim}(g(\mathbf x),g(\mathbf x_m^-))/\tau\big)}$$

It looks complicated, but **it is the cross-entropy of section 3.1**. The "classes" are the $M+1$ candidates, the logits are similarities, and the correct class is the positive: "which of these is the other view of my image?"

- $\mathbf x$ is the *anchor*, $\mathbf x^+$ the positive (other view), $\mathbf x^-_m$ the $M$ negatives (other images). On this slide $g$ stands for the whole network, encoder included.
- $\mathrm{sim}(\mathbf u,\mathbf v)=\dfrac{\mathbf u^\top\mathbf v}{\lVert\mathbf u\rVert\lVert\mathbf v\rVert}$ is the **cosine similarity**. It compares directions only, so the network cannot cheat by making vectors longer.
- $\tau$ is the **temperature**. A small $\tau$ exaggerates differences, so the most similar negatives (the *hard* ones) dominate the gradient.

**Where do negatives come from?** From the batch itself. With $N$ images there are $2N$ views, so each positive pair has $2(N-1)$ negatives. That is why SimCLR benefits from huge batches: a batch of 8192 gives 16,382 negatives.

**What the paper found**

!fig[67 0.5 0.1 1 0.88] Accuracy for pairs of augmentations. The diagonal (a single augmentation) is poor, and crop + colour is the best pair.

1. **Combining augmentations is crucial.** Crop + colour distortion is the best pair (about 56%, against 33% for crop alone and 19% for colour alone). Crops of one photo share the same colours, so without colour distortion the network can match colour histograms and learn nothing about the content.
2. **A non-linear projection head helps** the layer *before* it. The loss makes $\mathbf z$ ignore colour and orientation, which may still be useful later. $\mathbf h$ keeps that information.
3. **Larger batches and longer training** help more than in supervised learning.

**Improvement.** A linear classifier on frozen SimCLR features reaches **76.5%** top-1 on ImageNet, a 7% *relative* improvement over the previous self-supervised state of the art. It matches a supervised ResNet-50, although with a network 4 times wider (the "4×" point on slide 66).

**Limits.** It needs very large batches, and some "negatives" may actually show the same class as the anchor. The same loss between images and *text* gives **CLIP**, the subject of Lab 5.

```python
# [Written for these notes: the contrastive loss really is a cross-entropy]
def nt_xent(z1, z2, tau=0.5):
    """z1[i] and z2[i] are the projections of two views of image i. Shape (N, d)."""
    N = len(z1)
    z = F.normalize(torch.cat([z1, z2]), dim=1)        # unit vectors: dot product = cosine similarity
    s = z @ z.T / tau                                  # all similarities, (2N, 2N)
    s.fill_diagonal_(float("-inf"))                    # a view is not compared with itself
    target = torch.cat([torch.arange(N) + N, torch.arange(N)])   # index of the other view
    return F.cross_entropy(s, target)

torch.manual_seed(0)
a = torch.randn(64, 32)
print(f"unrelated views : {nt_xent(a, torch.randn(64, 32)):.3f}   (guessing among 127 candidates = ln 127 = {math.log(127):.3f})")
print(f"matching views  : {nt_xent(a, a + 0.1 * torch.randn(64, 32)):.3f}")
```

---
### 3.5 Output units (slides 68–71)

The hidden layers produce features. The output unit turns them into the **form the task needs**, and it goes in pair with the loss:

| Task | Assumed distribution | Output unit | Loss |
|---|---|---|---|
| Regression | Gaussian | linear | MSE |
| Binary classification | Bernoulli | sigmoid | binary cross-entropy |
| Multiclass classification | Categorical | softmax | categorical cross-entropy |

This table is the recipe of section 1.3 applied three times. **Learn it by heart.**

**Linear units**: $\hat{\mathbf y}=\Theta^{(L)}\mathbf a^{(L-1)}+\boldsymbol\theta_0^{(L)}$. No squashing means no saturation, so the gradient is always healthy.

**Softmax units**

!fig[70 0.4 0.2 1 0.95] Raw scores become probabilities, and the differences are amplified.

$$\mathrm{softmax}(\mathbf z)_k=\frac{\exp(z_k)}{\sum_j\exp(z_j)}$$

- The **exponential** makes every value positive and amplifies differences: a logit larger by 1 means a probability 2.7 times larger.
- The **denominator** makes the values sum to 1, so classes compete. Raising one lowers the others.
- Adding the same constant to all the logits changes nothing, because only differences matter. Libraries use this for numerical stability, by subtracting the maximum.
- With two classes, softmax reduces to a sigmoid of $z_1-z_2$.

**Why it pairs with cross-entropy.** $-\log\mathrm{softmax}(\mathbf z)_k=-z_k+\log\sum_j e^{z_j}$. The log cancels the exponential and the gradient is $\hat{\mathbf y}-\mathbf y$ again, the same cancellation as in section 3.2.

**In PyTorch**, `nn.CrossEntropyLoss` takes the **logits** and applies the softmax itself. Adding your own softmax before it is a common bug.

---
## 4. Hidden units: choosing the activation function

!fig[73 0.45 0.2 1 0.75] Every hidden unit does the same three steps. Only h changes.

Every unit computes $\mathbf z^{(\ell)}=\Theta^{(\ell)}\mathbf a^{(\ell-1)}+\boldsymbol\theta_0^{(\ell)}$ and then $\mathbf a^{(\ell)}=h(\mathbf z^{(\ell)})$, element by element.

**How to judge an activation.** In the backward pass the gradient is multiplied by $h'(z)$ at every layer. So look at the **derivative**, not just the curve:

- $h'$ much smaller than 1: the gradient fades with depth (*vanishing gradient*)
- $h'=0$: the gradient stops completely
- $h'=1$: the gradient passes unchanged

### 4.1 Saturating units: sigmoid and tanh (slides 75–77)

!fig[76 0.45 0.1 1 0.82] The derivative of the sigmoid (dashed) is at most 0.25 and almost 0 away from the centre.

**Sigmoid**: $\sigma(z)=\frac1{1+e^{-z}}$, $\ \sigma'=\sigma(1-\sigma)\le\frac14$.

- It **saturates**: for large $\lvert z\rvert$ the curve is flat and the gradient is almost 0.
- Even in the best case the gradient is divided by 4 at each layer. After 8 layers that is at most $0.25^8\approx0.000015$. Lab 2 (section 3) measures this effect in a deep sigmoid network that does not train; there, small initial weights shrink the gradient even more.
- Its output is always positive, so it is **not zero-centred**. The inputs of the next layer all share the same sign, so the gradients of all the weights of a unit do too, and the updates zig-zag.

**Tanh**: $\tanh(z)=\dfrac{e^z-e^{-z}}{e^z+e^{-z}}=2\sigma(2z)-1$, $\ \tanh'=1-\tanh^2\le1$.

- It is a rescaled sigmoid with output in $(-1,1)$: **zero-centred**, with a derivative up to 1. This trains better.
- It **still saturates** on both sides.

Sigmoids are still used where a value between 0 and 1 is needed: binary outputs and the gates of an LSTM (Lecture 10).

---
### 4.2 ReLU (slides 78–83)

!fig[81 0.4 0.1 1 0.92] ReLU and its derivative: 1 when active, 0 when not.

$$h(z)=\max\{0,z\},\qquad h'(z)=\begin{cases}1&z>0\\0&z<0\end{cases}$$

**History.** Fukushima used rectifying units in 1969 and in the Cognitron (1975). Nair & Hinton (2010) brought them back: on the NORB object dataset their rectified units had lower error than binary units in every configuration. With two pretrained layers it was 15.2% against 18.8%. AlexNet (2012) made ReLU the standard.

**Why it works**

1. **The gradient does not vanish on active units.** The derivative is exactly 1, however large $z$ is.
2. **It is cheap**: a comparison instead of an exponential.
3. **It gives sparsity**: units with $z<0$ output exactly 0, so only part of the network is active for each input.
4. **It is still non-linear.** For each input the network is linear, but different inputs activate different units. The result is a *piecewise linear* function with many pieces.

!fig[83 0.38 0.3 0.63 0.95] AlexNet, Figure 1: the ReLU network (solid) reaches 25% training error on CIFAR-10 six times faster than tanh (dashed).

**What about $z=0$?** There is no derivative there, so software picks one side (usually 0). Exact zeros are rare in floating point, so it does not matter in practice.

**Practical tip from the slides:** start biases at a small positive value such as 0.1, so most units are active at the beginning.

**Cons:** the output is not zero-centred, and units can die.

---
### 4.3 The dying ReLU problem (slides 84–86)

**What it is.** A unit whose $z$ is negative for **every** training example outputs 0 and has gradient 0. Its weights never change, so it stays dead.

**How it happens.** The update is $\Theta\leftarrow\Theta-\eta\hat{\mathbf g}$. If $\eta$ is too large, a single step can push the weights or the bias so far negative that $z<0$ for all the data. The unit then receives no gradient that could bring it back.

**Why it is usually not fatal.** A unit stays alive if *at least some* inputs activate it, because those inputs still update its weights. SGD sees different examples at each step, which gives it many chances.

*Lu et al., [arXiv:1903.06733](https://arxiv.org/abs/1903.06733)* study a different cause, the **initialization**. They prove that a ReLU network dies in probability as its depth goes to infinity, and propose an asymmetric initialization that prevents it.

**Remedies:** a lower learning rate, a better initialization, batch normalization (Lecture 6), or an activation with a non-zero slope on the left.

```python
# [Written for these notes: a high learning rate kills ReLU units]
X, y = make_spirals()
def dead_fraction(lr, act):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 64), act, nn.Linear(64, 64), act, nn.Linear(64, 3))
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    for _ in range(300):
        opt.zero_grad(); F.cross_entropy(net(X), y).backward(); opt.step()
    with torch.no_grad():
        z = net[2](net[1](net[0](X)))                 # pre-activations of the second hidden layer
    return (z <= 0).all(dim=0).float().mean().item()  # units that are negative for EVERY example

for lr in [0.1, 1.0, 3.0, 10.0]:
    print(f"learning rate {lr:5.1f}:  {dead_fraction(lr, nn.ReLU()):4.0%} of the ReLU units are dead")
```

**Reading the result:** a few units are dead even at a small learning rate, mostly because of the random initialization. The learning rate makes the difference: above a certain value it kills almost the whole layer.

---
### 4.4 The ReLU family (slides 87–89)

!fig[88 0 0.3 1 0.95] Four variants. They differ only in the slope on the negative side.

One formula covers them all:

$$h(\mathbf z,\boldsymbol\alpha)_i=\max\{0,z_i\}+\alpha_i\min\{0,z_i\}$$

For $z_i>0$ the second term is 0 and we get ReLU. For $z_i<0$ the first term is 0 and we get $\alpha_iz_i$. So **$\alpha_i$ is the slope on the left**. Since it is not zero, the unit cannot die.

| Variant | $\alpha_i$ | Comment |
|---|---|---|
| ReLU | $0$ | the reference |
| Absolute value (Jarrett et al., 2009) | $-1$ | gives $\lvert z\rvert$: the sign does not matter, e.g. an edge of either polarity |
| Leaky ReLU (Maas et al., 2013) | small, fixed (e.g. 0.01) | the simplest fix for dying units |
| Parametric ReLU (He et al., 2015) | **learned** | more flexible, slight risk of overfitting |
| Randomized ReLU (Xu et al., 2015) | **random** in training, fixed at test time | the noise acts as a regularizer |

They are useful, but **not universally better** than ReLU.

**ELU** (*Clevert, Unterthiner, Hochreiter, ICLR 2016, [arXiv:1511.07289](https://arxiv.org/abs/1511.07289)*)

$$h(z)=\begin{cases}z&z>0\\\alpha(e^z-1)&z\le0\end{cases}$$

- **Problem addressed:** ReLU outputs are never negative, so their mean is positive and shifts the input of the next layer (*bias shift*).
- **Idea:** allow negative values, which push the mean activation **towards zero**, as batch normalization does but with less computation.
- **Versus leaky ReLU:** ELU **saturates** at $-\alpha$ on the left, so very negative inputs all give about the same output. The authors call this a *noise-robust deactivation state*.
- **Cost:** it needs an exponential. And because it saturates, its gradient is small (not exactly zero) for very negative $z$.

---
### 4.5 Other units, and the table of derivatives (slides 90–93)

**Radial basis functions (RBF)**: $h_j(\mathbf x)=\exp\!\big(-\lVert\mathbf x-\mathbf c_j\rVert^2/r^2\big)$. The unit fires when $\mathbf x$ is **close to a template** $\mathbf c_j$, and $r$ sets how close. The output $\hat y=\sum_j\theta_j^{(2)}h_j(\mathbf x)$ is a weighted sum of bumps. For most inputs it is almost 0, so its gradient is too and it is hard to train.

**Softplus**: $h(z)=\log(1+e^z)$, a smooth ReLU. Its derivative is exactly the **sigmoid**. One might expect it to beat ReLU because it is smooth and never has a zero gradient, but in experiments it does worse (Glorot et al., 2011).

**Hard tanh**: $h(z)=\max(-1,\min(1,z))$, a cheap tanh made of straight pieces.

!fig[92 0.45 0.1 1 0.85] The derivatives compared. The sigmoid's never exceeds 0.25, while the others reach 1.

| Unit | $h(z)$ | $h'(z)$ | Max of $h'$ |
|---|---|---|---|
| sigmoid | $\sigma(z)$ | $\sigma(z)(1-\sigma(z))$ | 0.25 |
| tanh | $\tanh z$ | $1-\tanh^2z$ | 1 |
| ReLU | $\max\{0,z\}$ | 1 if $z>0$, else 0 | 1 |
| leaky ReLU | $\max\{0,z\}+\alpha\min\{0,z\}$ | 1 if $z>0$, else $\alpha$ | 1 |
| ELU | $z$ if $z>0$, else $\alpha(e^z-1)$ | 1 if $z>0$, else $\alpha e^z$ | 1 (for $\alpha\le1$) |
| softplus | $\log(1+e^z)$ | $\sigma(z)$ | 1 (as a limit) |

---
### 4.6 Paper: Swish (2017, slides 95–97)

*Ramachandran, Zoph, Le, "Searching for Activation Functions", [arXiv:1710.05941](https://arxiv.org/abs/1710.05941)*

**The problem.** Many hand-designed alternatives to ReLU had been proposed, and none replaced it because their gains were inconsistent.

**The idea.** Let a computer search. They combined simple unary and binary functions into candidates, with exhaustive and reinforcement-learning-based search, and tested them on small networks. The best one was

$$h(z)=z\,\sigma(\beta z)$$

!fig[96 0.45 0.1 1 0.95] Swish with β = 1, also called SiLU. Note the small dip below zero.

**How to read it:** the input $z$ times a **soft gate** $\sigma(\beta z)\in(0,1)$. ReLU is the same thing with a hard gate that is either 0 or 1.

- $\beta\to\infty$: the gate becomes a step and Swish becomes **ReLU**.
- $\beta=0$: the gate is always ½ and we get the linear function $z/2$.
- So $\beta$, fixed or learned, moves smoothly between linear and ReLU.

**Properties:** unbounded above (no saturation for large $z$), bounded below, **smooth**, and **non-monotonic**: it dips slightly below 0 before rising. The authors observed that many pre-activations fall inside this dip after training, which suggests that the network uses it.

**Improvement.** Simply replacing ReLU with Swish gives **+0.9%** ImageNet top-1 for Mobile NASNet-A and **+0.6%** for Inception-ResNet-v2. It tends to help more on deeper models. The cost is computing a sigmoid.

---
### 4.7 Paper: GELU (2016, slides 98–103)

*Hendrycks, Gimpel, "Gaussian Error Linear Units (GELUs)", [arXiv:1606.08415](https://arxiv.org/abs/1606.08415)*

**The observation.** ReLU and dropout do something similar: both multiply a neuron by 0 or 1. ReLU decides from the **sign** of the input, dropout decides at **random**, ignoring the input. Can we merge the two?

**The derivation** (slide 101)

1. Multiply $z$ by a random gate $m\sim\mathrm{Bernoulli}(\Phi(z))$, where $\Phi(z)=P(Z\le z)$ with $Z\sim\mathcal N(0,1)$. The larger $z$ is **compared with typical inputs**, the more likely it is kept. A Gaussian is used because pre-activations are roughly Gaussian, especially with batch normalization.
2. A random output is inconvenient at test time, so take the **expected value**:

$$\mathbb E[z\,m]=\Phi(z)\cdot z+(1-\Phi(z))\cdot0=z\,\Phi(z)=\mathrm{GELU}(z)$$

!fig[101 0.6 0.3 1 0.85] The gate Φ(z) (dashed orange) and the resulting GELU.

**Computing it.** $\Phi$ has no elementary formula. It is written with the error function, or approximated:

$$\mathrm{GELU}(z)=\frac z2\Big[1+\mathrm{erf}\big(z/\sqrt2\big)\Big]\approx0.5\,z\Big(1+\tanh\big[\sqrt{2/\pi}\,(z+0.044715z^3)\big]\Big)$$

You don't need to memorize the approximation. It exists because it was cheaper to compute.

> **Say it at the oral.** ReLU gates the input by its *sign*. GELU weights it by its *percentile* Φ(z), which is the expected value of an input-dependent dropout.

**Versus Swish.** The same structure $z\times$ gate, with $\Phi(z)$ instead of $\sigma(z)$. The two curves are nearly identical.

**Results** (median test error, lower is better)

| Dataset | GELU | ReLU | ELU |
|---|---|---|---|
| TIMIT (speech frames) | **29.3%** | 29.5% | 29.6% |
| CIFAR-10 (9-layer CNN) | **7.89%** | 8.16% | 8.41% |
| CIFAR-100 (Wide ResNet 40-4) | **20.74%** | 21.77% | 22.98% |

The gains are small but consistent. GELU became the standard in Transformers such as BERT and GPT-3.

```python
# [Written for these notes]
z = torch.linspace(-4, 4, 400, requires_grad=True)
funcs = {"ReLU": F.relu, "ELU": F.elu, "Swish / SiLU": F.silu, "GELU": F.gelu}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
for name, h in funcs.items():
    a = h(z)
    g, = torch.autograd.grad(a.sum(), z)
    ax1.plot(z.detach(), a.detach(), label=name); ax2.plot(z.detach(), g, label=name)
ax1.set_title("h(z)"); ax1.set_ylim(-1.2, 3); ax2.set_title("h'(z): the gradient that flows back"); ax1.legend(); plt.show()

# GELU really is the average of a random gate
v = torch.tensor(0.7); gate = torch.bernoulli(torch.full((200_000,), torch.distributions.Normal(0, 1).cdf(v).item()))
print(f"average of z*m = {(v * gate).mean():.4f}    GELU(0.7) = {F.gelu(v):.4f}")
```

**So which one should you use?** ReLU is the safe default, especially in CNNs. GELU or Swish are common in Transformers and very deep models. Avoid sigmoid and tanh in deep hidden layers.

---
## 5. Architecture design: depth and width

### 5.1 The universal approximation theorem (slides 106–109)

*Cybenko, "Approximation by superpositions of a sigmoidal function", 1989. Hornik, Stinchcombe & White, 1989.*

!fig[107 0.385 0 1 0.95] One hidden layer of sigmoid units with a linear output. On the right, 8 units already follow the target curve.

**Statement.** Take one hidden layer of $H$ sigmoid units and a linear output:

$$\hat y(\mathbf x)=\sum_{j=1}^H\theta_j^{(2)}\,\sigma\big(\boldsymbol\theta_j^{(1)\top}\mathbf x+\theta_{j,0}^{(1)}\big)$$

For every continuous $f$ on $[0,1]^n$ and every $\varepsilon>0$, there exist an $H$ and weights such that $\ \sup_{\mathbf x\in[0,1]^n}\lvert\hat y(\mathbf x)-f(\mathbf x)\rvert<\varepsilon$.

In words: *choose how small the error must be, and some finite network achieves it at every point of the domain.*

**Intuition (1-D).** A sigmoid with large weights is almost a step. The difference of two steps is a **bump**. With enough bumps of the right height you can build any curve, like a bar chart with very thin bars.

**The conditions matter**: $f$ must be *continuous*, the domain *compact* (closed and bounded), and $H$ large enough. Leshno et al. (1993) extended the result to other activations, including ReLU. Any **non-polynomial** activation works.

```python
# [Written for these notes: two steps make a bump, many bumps make a curve]
x = torch.linspace(0, 1, 500)[:, None]
f = torch.sin(6 * x) + 0.4 * torch.cos(15 * x)
fig, axes = plt.subplots(1, 4, figsize=(15, 3))
s = lambda c: torch.sigmoid(100 * (x - c))
axes[0].plot(x, s(.4), "--"); axes[0].plot(x, s(.6), "--"); axes[0].plot(x, s(.4) - s(.6), c="teal", lw=2)
axes[0].set_title("step - step = bump")
for ax, H in zip(axes[1:], [5, 15, 50]):
    edges = torch.linspace(0, 1, H + 1)
    y_hat = sum(f[int((a + b) / 2 * 499)] * (torch.sigmoid(400 * (x - a)) - torch.sigmoid(400 * (x - b)))
                for a, b in zip(edges[:-1], edges[1:]))
    ax.plot(x, f, "--", c="gray"); ax.plot(x, y_hat, c="teal"); ax.set_title(f"{H} bumps = {2*H} hidden units")
plt.show()
```

**What the theorem does NOT say** (the part most often asked)

| It guarantees | It does not guarantee |
|---|---|
| Good weights **exist** | That gradient descent will **find** them |
| Some finite $H$ is enough | **How large** $H$ is: it can grow exponentially with the input dimension |
| A good fit of $f$ | **Generalization** from a finite dataset: it may overfit |

> **Say it at the oral.** Universal approximation is about *representation*, not about *learning*. It tells us a solution exists, not how big the network is or how to find it.

---
### 5.2 Then why go deep? (slides 110–112)

**Theory.** Some functions need exponentially many units in a shallow network but few in a deep one. Each ReLU layer can *fold* the input space, and whatever the next layers draw is repeated on every fold. So the number of linear regions can grow **exponentially with depth**, but only polynomially with width (Montúfar et al., 2014).

**Intuition.** Depth reuses work. Edges make parts, parts make objects. A shallow network would have to learn each complete pattern separately.

**Evidence** (*Goodfellow et al., "Multi-digit Number Recognition from Street View Imagery", [arXiv:1312.6082](https://arxiv.org/abs/1312.6082)*)

!fig[110 0.39 0.15 1 0.75] Reading house numbers: test accuracy grows with the number of layers.

Is it depth, or just having more parameters? The next figure separates the two:

!fig[111 0.38 0.2 1 0.75] With 3 layers, adding parameters stops helping early. The 11-layer network keeps improving.

The shallow networks stop improving at around 20 million parameters and then get worse (overfitting), while the 11-layer one makes good use of over 60 million. So **depth is a useful assumption about the problem** (the solution is a composition of simpler steps), not just a way to add capacity.

**But it isn't only depth.** In the comparison of CNN families (slide 112, Bianco et al., 2018), VGG has the most parameters and many operations, yet more modern designs are more accurate with less. *How* the layers are connected matters too (Lecture 8).

### 5.3 Paper: ConvNeXt, "A ConvNet for the 2020s" (2022, slides 113–114)

*Liu et al., CVPR 2022, [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)*

!fig[113 0.425 0.1 1 0.65] ImageNet accuracy of ConvNets (purple) and vision Transformers (orange). Bubble area is the computing cost.

**The question.** Vision Transformers had overtaken CNNs. Was it because **attention** is superior, or because Transformers came with more modern **design and training choices**?

**The method.** Start from a standard ResNet and "modernize" it step by step towards the design of a Transformer, **without ever adding attention**.

**The result.** A pure CNN reaches **87.8%** ImageNet top-1 and beats Swin Transformers on COCO detection and ADE20K segmentation.

**The lesson for this lecture.** The details of an architecture (activation, normalization, layer layout) can matter as much as the headline idea. One of the changes was replacing ReLU with GELU. The block itself is explained in Lecture 8, and Transformers in Lecture 12.

---
## 6. Exam practice

Try to answer aloud first, then open the answer.

<details><summary><b>1. Where does the cross-entropy loss come from?</b></summary>

From maximum likelihood. For a binary label we assume a Bernoulli distribution whose parameter is predicted by the model, p(y|x) = ŷ^y (1−ŷ)^(1−y). The negative log of this, summed over the i.i.d. data, is the binary cross-entropy. In the same way, a Gaussian assumption gives MSE.
</details>

<details><summary><b>2. Why not use MSE for classification?</b></summary>

With a sigmoid output, the gradient of MSE contains σ′(z), which is almost 0 when the unit saturates. A confidently wrong prediction would barely be corrected. With cross-entropy σ′(z) cancels and the gradient is ŷ − y, so larger mistakes get larger corrections.
</details>

<details><summary><b>3. Why can't a linear model solve XOR, and how does a hidden layer fix it?</b></summary>

XOR is not linearly separable: the four conditions on the weights contradict each other. A hidden layer with a non-linearity maps (0,1) and (1,0) to the same point, and in this new space one line separates the classes. Without the non-linearity, two linear layers are still one linear layer.
</details>

<details><summary><b>4. Why did ReLU replace the sigmoid? What are its problems?</b></summary>

The derivative of the sigmoid is at most 0.25 and almost 0 when saturated, so gradients vanish in deep networks. ReLU has derivative 1 for positive inputs, is cheap to compute and gives sparse activations. Its problems: the output is not zero-centred, and units can die when their input is negative for all the data, often because of a high learning rate. Leaky ReLU, PReLU and ELU address this.
</details>

<details><summary><b>5. What is GELU and what is the intuition?</b></summary>

GELU(z) = z Φ(z), with Φ the CDF of a standard normal. Imagine randomly keeping z with probability Φ(z), a dropout that depends on the input. GELU is the expected value of that. ReLU gates by sign, GELU weights by percentile. It is smooth and non-monotonic, and is used in BERT and GPT-3.
</details>

<details><summary><b>6. State the universal approximation theorem and its limits.</b></summary>

A network with one hidden layer of enough sigmoid units and a linear output can approximate any continuous function on a compact domain with any accuracy. It only guarantees that the weights exist. It does not say how many units are needed, that training will find them, or that the network will generalize.
</details>

<details><summary><b>7. If one hidden layer is enough, why use deep networks?</b></summary>

Because the shallow one may need exponentially many units. Deep networks reuse intermediate features, and the number of linear regions can grow exponentially with depth. Empirically, in the Street View experiment, adding parameters to a 3-layer network stopped helping, while an 11-layer network kept improving.
</details>

<details><summary><b>8. Explain SimCLR and its loss.</b></summary>

Self-supervised learning: two augmentations of the same image form a positive pair, the other images in the batch are negatives. An encoder f and a projection head g map them to vectors, and the InfoNCE loss is a cross-entropy over similarities that asks to recognise the positive among the negatives. Key findings: combining crop and colour distortion, a non-linear projection head that is discarded afterwards, and large batches.
</details>

<details><summary><b>9. Which output unit and loss do you use for regression, binary and multiclass classification?</b></summary>

Regression: linear unit and MSE (Gaussian). Binary: sigmoid and binary cross-entropy (Bernoulli). Multiclass: softmax and categorical cross-entropy (categorical distribution).
</details>

---
## Sources

**Books:** Goodfellow, Bengio & Courville, [*Deep Learning*](https://www.deeplearningbook.org), ch. 5–6. Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 3–5.

**Papers opened while writing these notes:** [SimCLR](https://arxiv.org/abs/2002.05709), [Swish](https://arxiv.org/abs/1710.05941), [GELU](https://arxiv.org/abs/1606.08415), [Dying ReLU](https://arxiv.org/abs/1903.06733), [ELU](https://arxiv.org/abs/1511.07289), [Street View numbers](https://arxiv.org/abs/1312.6082), [ConvNeXt](https://arxiv.org/abs/2201.03545).

**Cited as on the slides or in the textbooks, not opened:** Cybenko 1989; Hornik et al. 1989; Leshno et al. 1993; Montúfar et al. 2014; Nair & Hinton 2010; Fukushima 1969 and 1975; Glorot et al. 2011; Krizhevsky et al. 2012; Bianco et al. 2018; and the papers in the ReLU family table.

**Code:** cells marked *From Lab 1* come from the course labs (D. Berasi). Cells marked *Written for these notes* do not.
