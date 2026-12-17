<!-- slides: Lec15_Diffusion_Models.pdf -->
# Lecture 15: Diffusion Models

**The story of the lecture in five lines**

1. **Forward process:** add a little Gaussian noise to an image, many times, until only noise is left. Nothing is learned.
2. **Reverse process:** a network learns to remove the noise, one small step at a time. Starting from pure noise, we get a new image.
3. The theory is that of a **VAE with many levels**. The final loss is very simple: **predict the noise** that was added (mean squared error).
4. The same model can be seen as learning the **score**, the direction in which the data become more probable. This leads to SDEs, ODEs and faster samplers (**DDIM**).
5. **Guidance** makes the image follow a class or a text. **Latent diffusion** works in a compressed space, and gives Stable Diffusion.

| Symbol | Meaning |
|---|---|
| $x_0$ | clean image |
| $x_t$, $t=1,\dots,T$ | image after $t$ steps of noise; $x_T$ is almost pure noise ($T=1000$) |
| $\beta_t$ | variance of the noise added at step $t$ (the *noise schedule*) |
| $\alpha_t=1-\beta_t$ | how much signal is kept in one step |
| $\bar\alpha_t=\prod_{s=1}^t\alpha_s$ | how much signal is left after $t$ steps |
| $\epsilon\sim\mathcal N(0,I)$ | the noise |
| $\epsilon_\theta(x_t,t)$ | the network, which predicts the noise |
| $q$, $p_\theta$ | forward process (fixed), reverse process (learned) |

---
## 1. Why diffusion models (slides 3–12)

Sora, DALL·E 3, Midjourney and Stable Diffusion 3 are the examples on the slides.

**A short history**

| Year | Work | Contribution |
|---|---|---|
| 2014 | GAN | sharp and fast; dominates until about 2020 |
| 2015 | Sohl-Dickstein et al. | the **first diffusion model**, inspired by thermodynamics |
| 2019 | Song & Ermon (NCSN) | learn the score at many noise levels |
| 2020 | **DDPM**, Ho et al. | predict the noise: diffusion gives excellent images |
| 2021 | DDIM, Score SDE, "Diffusion beats GANs" | faster, unified theory, better than GANs on ImageNet |
| 2022 | **Latent diffusion** / Stable Diffusion | cheap enough for everyone, controlled by text |
| 2023 | DiT | a Transformer replaces the U-Net |

**Why did it take five years?** The idea of 2015 was right, but training was unstable and sampling very slow. Three things changed in 2020 (slide 12): the network **predicts the noise**, the **noise schedule** keeps the variance constant, and a strong **U-Net** is used.

---
## 2. The idea (slides 13–20)

!fig[14 0.03 0.3 0.98 0.75] Every generative model turns a simple distribution into the distribution of the data.

Two questions separate the models: which **latent space**, and how to **measure the similarity** of two distributions?

| Model | Latent | How it learns |
|---|---|---|
| GAN | small vector | a discriminator |
| VAE | small vector, found by an encoder | ELBO |
| **Diffusion** | noisy versions of the image, **same size** | ELBO over many noise levels |

!fig[16 0.04 0.3 0.92 0.9] Diffusion models are explicit-density models, with an approximate likelihood, like VAEs.

!fig[18 0.1 0.29 0.9 0.91] Destroying is easy: a spiral becomes a Gaussian cloud by adding noise.

!fig[19 0.15 0.27 0.85 0.89] Forward: from image to noise, fixed. Reverse: from noise to image, learned. (Here the last time is called 1 instead of T.)

**Why is it a good idea?** To create an image from noise in **one jump**, as a GAN does, is very difficult. To remove **a little noise** is an easy problem, and it has a known target, so it is normal supervised learning. Diffusion divides one hard problem into many easy ones.

---
## 3. The forward process (slides 21–28)

Like a drop of ink in water: the structure is slowly lost, until everything is uniform.

### 3.1 One step

$$q(x_t\mid x_{t-1})=\mathcal N\big(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_tI\big)\quad\Longleftrightarrow\quad x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon$$

In each step we **shrink** the image a little and **add** a little noise.

**Why shrink?** To keep the variance constant. If $x_{t-1}$ has variance 1, the new variance is $(1-\beta_t)\cdot1+\beta_t=1$. Without the factor, the values would grow at every step. This is called **variance preserving**.

It is a **Markov chain**: each step depends only on the previous one, so the whole path is a product:

$$q(x_{1:T}\mid x_0)=\prod_{t=1}^Tq(x_t\mid x_{t-1})$$

### 3.2 The jump: any step in one shot (slides 24, 27)

$$\boxed{q(x_t\mid x_0)=\mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big)\quad\Longleftrightarrow\quad x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon}$$

**Where does it come from?** Write two steps, one inside the other:

$$x_2=\sqrt{\alpha_2}\big(\sqrt{\alpha_1}x_0+\sqrt{1-\alpha_1}\,\epsilon_1\big)+\sqrt{1-\alpha_2}\,\epsilon_2=\sqrt{\alpha_1\alpha_2}\,x_0+\underbrace{\sqrt{\alpha_2(1-\alpha_1)}\,\epsilon_1+\sqrt{1-\alpha_2}\,\epsilon_2}_{\text{sum of two Gaussians}}$$

The sum of independent Gaussians is a Gaussian, and the **variances add**: $\alpha_2(1-\alpha_1)+(1-\alpha_2)=1-\alpha_1\alpha_2$. So two steps equal one step with $\bar\alpha_2=\alpha_1\alpha_2$. Repeat for $t$ steps.

**Why is it so important?** For training we can pick a random $t$ and compute $x_t$ **immediately**, without running the chain. Writing it with $\epsilon$ outside is the same reparameterization trick as in the VAE (Lecture 14).

### 3.3 The noise schedule (slides 25–26)

!fig[25 0.03 0.28 0.97 0.81] Each step adds little noise, but the effect multiplies: the signal goes from 1 to about 0.

- **Linear** (DDPM): $\beta_t$ grows from $10^{-4}$ to $0.02$. *Problem:* it destroys the image too quickly, so the last steps are already pure noise and teach almost nothing.
- **Cosine** (Nichol & Dhariwal, [2021](https://arxiv.org/abs/2102.09672)): directly chooses how the signal $\bar\alpha_t$ should decrease, following a squared cosine. Information is lost more gradually. It improves likelihood and quality, above all at low resolution.

```python
# [Written for these notes: the chain and the jump are the same thing; linear and cosine schedules]
import math, torch, torch.nn as nn
import matplotlib.pyplot as plt
torch.manual_seed(0)

T = 1000
beta = torch.linspace(1e-4, 0.02, T); alpha = 1 - beta; abar = alpha.cumprod(0)       # index 0 is step 1

x = torch.full((200_000,), 1.5)                                                       # many copies of the same "pixel"
for t in range(300): x = (1 - beta[t]).sqrt() * x + beta[t].sqrt() * torch.randn_like(x)
print(f"after 300 steps, one by one: mean {x.mean():.3f}  std {x.std():.3f}")
print(f"with the formula, one jump:  mean {1.5 * abar[299].sqrt():.3f}  std {(1 - abar[299]).sqrt():.3f}")
print(f"signal left at the end: sqrt(abar_T) = {abar[-1].sqrt():.4f}")

f = lambda t: torch.cos((t / T + 0.008) / 1.008 * math.pi / 2) ** 2                   # cosine schedule, from the paper
t = torch.arange(T)
plt.figure(figsize=(6, 3)); plt.plot(abar, label="linear"); plt.plot(f(t) / f(torch.tensor(0.)), label="cosine")
plt.xlabel("step t"); plt.ylabel(r"signal left, $\bar\alpha_t$"); plt.legend(); plt.show()
```

### 3.4 What happens to the distribution (slide 28)

!fig[28 0.15 0.44 0.85 0.91] The distribution of the data, with several peaks, becomes one smooth Gaussian.

Adding noise to the data is a **convolution** of their distribution with a Gaussian: the peaks are smoothed until a single bell remains. The end does not depend on the starting image, so we always know **where to start** when we generate: $\mathcal N(0,I)$.

---
## 4. The reverse process

### Paper: DDPM (2020, slides 29–39)

*Ho, Jain & Abbeel, [arXiv:2006.11239](https://arxiv.org/abs/2006.11239). The theory comes from Sohl-Dickstein et al., [arXiv:1503.03585](https://arxiv.org/abs/1503.03585).*

### 4.1 The problem (slides 30–33)

!fig[30 0.02 0.5 1 0.85] We want to go from right to left.

We need $q(x_{t-1}\mid x_t)$. By Bayes' rule it contains $q(x_t)$, the distribution of **all** noisy images, so it would require knowing the distribution of the data. It is **intractable**.

**The solution:** approximate it with a network:

$$p(x_T)=\mathcal N(0,I),\qquad p_\theta(x_{t-1}\mid x_t)=\mathcal N\big(\mu_\theta(x_t,t),\ \sigma_t^2I\big),\qquad p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^Tp_\theta(x_{t-1}\mid x_t)$$

**Why can it be a Gaussian?** A classical result (Feller, 1949): if the steps are **very small**, the reverse of a Gaussian diffusion is Gaussian too. This is the reason for having **many** steps. With big steps, a noisy image could come from very different images, and one Gaussian could not describe them all.

**What does the network predict?** Only the mean. The variance is fixed, $\sigma_t^2=\beta_t$ (Nichol & Dhariwal later learn it, which improves the likelihood). There is **one network for all the steps**, which receives $t$ as an input.

### 4.2 It is a VAE with many levels (slide 34)

!fig[34 0.53 0.32 0.95 0.88] GAN, VAE and diffusion compared.

| | VAE | Diffusion |
|---|---|---|
| Encoder | learned | **fixed**: add noise |
| Latents | one, small | $x_1,\dots,x_T$, **as large as the image** |
| Decoder | used once | the **same network**, used $T$ times |

### 4.3 The bound, step by step (slides 35–36)

We want to maximize the likelihood of the training images. As in the VAE, we cannot compute it.

**Step 1.** Sum over all the paths that end in $x_0$:
$$p_\theta(x_0)=\int p_\theta(x_{0:T})\,dx_{1:T}$$

**Step 2.** Multiply and divide by the forward process, from which we can sample:
$$=\int q(x_{1:T}\mid x_0)\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}dx_{1:T}=\mathbb E_{q(x_{1:T}\mid x_0)}\Big[\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\Big]$$

**Step 3.** Jensen's inequality: $-\log$ is convex, so $-\log\mathbb E[\cdot]\le\mathbb E[-\log\,\cdot\,]$:
$$-\log p_\theta(x_0)\ \le\ \mathbb E_{q}\Big[-\log\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\Big]$$

It is the **ELBO** with the sign changed: a lower bound on the likelihood is an upper bound on the loss. Both numerator and denominator are products over the steps, so the logarithm becomes a sum, with one term for each step:

$$L=\mathbb E_q\Big[\underbrace{D_{KL}(q(x_T\mid x_0)\Vert p(x_T))}_{L_T}+\sum_{t>1}\underbrace{D_{KL}(q(x_{t-1}\mid x_t,x_0)\Vert p_\theta(x_{t-1}\mid x_t))}_{L_{t-1}}\underbrace{-\log p_\theta(x_0\mid x_1)}_{L_0}\Big]$$

### 4.4 The three terms (slide 37)

| Term | Meaning | Learned? |
|---|---|---|
| $L_T$ **prior matching** | is the last image really pure noise? | no: it has no parameters, it is a constant |
| $L_{t-1}$ **denoising matching** | is the network's step like the true one? | **yes: here the model learns** |
| $L_0$ **reconstruction** | is the final clean image right? | yes |

**The key trick** is the target $q(x_{t-1}\mid x_t,x_0)$. Without $x_0$ the reverse step is intractable. But in training we **know** the original image, and then the step is a Gaussian with a known formula.

### 4.5 From the bound to the simple loss (slide 38)

**1. KL between Gaussians.** With the same fixed variance, it is the distance between the means:
$$L_{t-1}=\mathbb E_q\Big[\frac1{2\sigma_t^2}\lVert\tilde\mu_t(x_t,x_0)-\mu_\theta(x_t,t)\rVert^2\Big]+\text{const}$$

**2. Predict the noise.** In the formula of the true mean $\tilde\mu_t$, replace $x_0$ using the jump, $x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$. After simplifying:
$$\tilde\mu_t=\frac1{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\Big)$$

The network already knows $x_t$. **The only unknown is $\epsilon$.** So let the network predict that, and give $\mu_\theta$ the same form with $\epsilon_\theta$ in place of $\epsilon$. The difference of the means becomes a difference of noises, multiplied by a weight that depends on $t$.

**3. Drop the weight.** Ho et al. found that the images are better without it:

$$\boxed{L_{simple}=\mathbb E_{x_0,\,\epsilon,\,t}\Big[\big\lVert\epsilon-\epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\rVert^2\Big]}$$

**Why does removing it help?** The original weights are large for small $t$, where there is very little noise to remove. Without them, the network concentrates on the **harder** steps, with more noise, which decide the content of the image.

### 4.6 The two algorithms (slide 39)

!fig[39 0.02 0.28 0.98 0.69] Left: training. Right: sampling. The red boxes are the noisy image and the learned mean.

**Training:** (1) take an image; (2) choose a random $t$; (3) draw the noise $\epsilon$; (4) build $x_t$ with the jump; (5) ask the network for the noise, and minimize the squared error.

**Sampling:** start from $x_T\sim\mathcal N(0,I)$ and, for $t=T,\dots,1$,

$$x_{t-1}=\underbrace{\frac1{\sqrt{\alpha_t}}\Big(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big)}_{\text{remove a little noise: }\mu_\theta}+\underbrace{\sigma_tz}_{\text{add a little new noise}},\qquad z\sim\mathcal N(0,I)$$

with no new noise at the last step.

**Why add noise again while cleaning?** Because the reverse step is a **distribution**, with a mean and a variance, and we must *sample* from it. Taking only the mean at each step would not give the right distribution.

**The difference to remember:** training uses **one** random step at a time, so it is cheap. Sampling needs **all** the steps in sequence: 1000 calls to the network.

**The improvement.** FID of **3.17** on CIFAR-10, the state of the art at the time, with a simple and stable loss and no discriminator. **The limit:** slow sampling, and a likelihood that is not competitive with other likelihood-based models.

> **Say it at the oral.** The forward process adds noise and is fixed; with the closed form we jump to any step. The network predicts the noise, with a squared error, which comes from the ELBO: KL between Gaussians = distance between means = distance between noises. To sample, we start from noise and denoise T times.

---
### 4.7 A complete DDPM

The same algorithms, on the spiral of slides 17–18.

```python
# [Written for these notes: Algorithms 1 and 2 of slide 39]
def spiral(n):
    r = torch.rand(n).sqrt(); a = 4 * math.pi * r + 0.5
    return 2 * torch.stack([r * a.cos(), r * a.sin()], 1) + 0.02 * torch.randn(n, 2)

class NoisePredictor(nn.Module):                                              # eps_theta(x_t, t, c); c = 0 means "no condition"
    def __init__(self, classes=0, n=256):
        super().__init__(); self.emb = nn.Embedding(classes + 1, 32)
        self.net = nn.Sequential(nn.Linear(62, n), nn.SiLU(), nn.Linear(n, n), nn.SiLU(), nn.Linear(n, n), nn.SiLU(), nn.Linear(n, 2))
    def forward(self, x, t, c=None):
        c = torch.zeros_like(t) if c is None else c
        ft = (t[:, None] / T) * 2 ** torch.arange(6) * math.pi / 2            # Fourier features of the time
        fx = (x[:, :, None] * 2. ** torch.arange(4)).flatten(1)               # and of the position
        return self.net(torch.cat([x, fx.sin(), fx.cos(), ft.sin(), ft.cos(), self.emb(c)], 1))

def train(model, data, steps, p_uncond=0.1, n=512):
    opt = torch.optim.Adam(model.parameters(), 2e-3); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x0, c = data(n)
        if c is not None: c = torch.where(torch.rand(n) < p_uncond, 0, c)     # used in section 8
        t, eps = torch.randint(0, T, (n,)), torch.randn(n, 2)                 # random step, random noise
        x_t = abar[t, None].sqrt() * x0 + (1 - abar[t, None]).sqrt() * eps    # the jump
        loss = ((eps - model(x_t, t, c)) ** 2).mean()                         # L_simple
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

@torch.no_grad()
def ddpm_sample(model, n, show=(200, 100, 40, 0)):
    x = torch.randn(n, 2); shots = [x]
    for t in reversed(range(T)):
        eps = model(x, torch.full((n,), t))
        x = (x - beta[t] / (1 - abar[t]).sqrt() * eps) / alpha[t].sqrt()      # the mean
        if t > 0: x = x + beta[t].sqrt() * torch.randn_like(x)                # new noise, except at the end
        if t in show: shots.append(x)
    return shots

def plot(points, titles, size=2.4):
    fig, axes = plt.subplots(1, len(points), figsize=(size * len(points), size + .2))
    for ax, p, title in zip(axes, points, titles):
        ax.scatter(*p.T, s=1.5, c="teal"); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    plt.tight_layout(); plt.show()

torch.manual_seed(0); model = NoisePredictor(); train(model, lambda n: (spiral(n), None), 8000)
x0 = spiral(1000); steps = [0, 40, 100, 200, 999]
plot([abar[t].sqrt() * x0 + (1 - abar[t]).sqrt() * torch.randn_like(x0) for t in steps], [f"forward, t = {t}" for t in steps])
plot(ddpm_sample(model, 1000), ["reverse: pure noise", "t = 200", "t = 100", "t = 40", "t = 0: new samples"])
```

---
## 5. Another view: the score (slides 40–43)

*Song & Ermon, 2019, [arXiv:1907.05600](https://arxiv.org/abs/1907.05600)*

### 5.1 The score function

$$s(x)=\nabla_x\log p(x)$$

It is a vector field: at every point, the arrow says **in which direction to move to make $x$ more probable**. Careful: the gradient is with respect to the **data** $x$, not to the parameters.

!fig[42 0.565 0.28 1 0.83] The arrows point towards the two groups of data. The red path goes from noise to a sample.

**Why is it convenient?** A density must integrate to 1: $p(x)=e^{f(x)}/Z$, and the constant $Z$ is impossible to compute. In the score it disappears: $\nabla_x\log p=\nabla_xf-\nabla_x\log Z=\nabla_xf$, because $Z$ does not depend on $x$.

### 5.2 Langevin dynamics: from the score to samples

$$x_{i+1}=x_i+\frac\eta2\nabla_x\log p(x_i)+\sqrt\eta\,z_i,\qquad z_i\sim\mathcal N(0,I)$$

Climb towards more probable regions, with a little noise at each step. **Without noise**, all the points would stop on the peaks. With noise, they explore the whole distribution.

**Why many noise levels?** Where there are no data, the score cannot be learned well, and that is exactly where we start. If we add **a lot of noise**, the data fill the whole space and the score is defined everywhere. So we learn the score at many levels, and in sampling we go from the strongest noise to the weakest.

### 5.3 Predicting the noise = learning the score (slide 43)

Take $q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$. The logarithm of a Gaussian is $-\frac{\lVert x-\mu\rVert^2}{2\sigma^2}$ plus a constant, and its gradient is $-\frac{x-\mu}{\sigma^2}$. So:

$$\nabla_{x_t}\log q(x_t\mid x_0)=-\frac{x_t-\sqrt{\bar\alpha_t}x_0}{1-\bar\alpha_t}=-\frac{\sqrt{1-\bar\alpha_t}\,\epsilon}{1-\bar\alpha_t}=-\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}$$

$$\boxed{s_\theta(x_t,t)=-\frac{\epsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}}}$$

**In words:** the noise points away from the data, the score points towards the data. They are the same arrow with opposite sign and a different length.

---
## 6. Continuous time: SDE and ODE (slides 44–47)

*Song et al., 2021, [arXiv:2011.13456](https://arxiv.org/abs/2011.13456)*

### 6.1 From steps to an SDE

If the steps become infinitely many and infinitely small, the chain becomes a **stochastic differential equation**:

$$dx=\underbrace{f(x,t)\,dt}_{\text{drift: deterministic}}+\underbrace{g(t)\,dw}_{\text{noise}}$$

**For DDPM:** when $\beta$ is small, $\sqrt{1-\beta}\approx1-\frac\beta2$. So $x_t-x_{t-1}\approx-\frac{\beta_t}2x_{t-1}+\sqrt{\beta_t}\,z$, that is $f(x,t)=-\frac12\beta(t)x$ (shrink) and $g(t)=\sqrt{\beta(t)}$ (noise).

### 6.2 Reversing it

A result by Anderson (1982): every such SDE has a reverse one, from noise to data:

$$dx=\big[f(x,t)-g(t)^2\,\nabla_x\log p_t(x)\big]dt+g(t)\,d\bar w$$

$f$ and $g$ are known, because we chose them. **The only unknown is the score**, and the network gives it to us. So DDPM and score-based models are **the same method**: two ways to solve this equation, with different $f$ and $g$.

### 6.3 The probability-flow ODE

Remove the noise and **halve** the score term:

$$dx=\Big[f(x,t)-\frac12g(t)^2\,\nabla_x\log p_t(x)\Big]dt$$

!fig[46 0.522 0.28 0.97 0.97] Random paths (SDE) and smooth paths (ODE), but the same distribution at every time.

| | SDE | ODE |
|---|---|---|
| Path | random | deterministic, smooth |
| Same $x_T$ gives | a different image each time | always the **same image** |
| Steps | many | **few**: a smooth curve can be followed with large steps |
| Extra | | invertible, exact likelihood |

!fig[47 0.04 0.545 1 0.92] Left: each image has its own path. Right: moving between two codes changes the image smoothly.

Since the ODE is a one-to-one map between images and noise, $x_T$ is a **latent code**, as in a VAE. We can encode an image, interpolate between two, and decode.

---
## 7. Faster sampling and architectures

### 7.1 Paper: DDIM (2021, slide 49)

*Song, Meng & Ermon, [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)*

**The problem.** 1000 calls in sequence to the network for a single image.

**The idea.** The loss of DDPM uses only $q(x_t\mid x_0)$, the jump, and never the single steps of the chain. So there are **other processes**, not Markovian, with the **same loss**. We can take a network already trained and sample in another way, **without retraining**:

!fig[49 0.2 0.56 0.8 0.95] DDPM: 1000 small steps. DDIM: a few large jumps.

1. From $x_t$, estimate the clean image: $\hat x_0=\dfrac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}$
2. Go back to a much lower noise level $s<t$, with the **same** predicted noise: $x_s=\sqrt{\bar\alpha_s}\,\hat x_0+\sqrt{1-\bar\alpha_s}\,\epsilon_\theta(x_t,t)$

No random noise is added, so it is **deterministic**: it is closely related to the ODE above. *(These two formulas are from the paper, not from the slides.)*

**The improvement.** Good images in 20–50 steps, from 10 to 50 times faster. With fewer steps the quality decreases. More recent solvers (DPM-Solver, Heun) need 10–20.

```python
# [Written for these notes: DDIM with the network trained above, not retrained]
@torch.no_grad()
def ddim_sample(eps_fn, n, steps):
    x = torch.randn(n, 2); ts = torch.linspace(T - 1, 0, steps).long().tolist()
    for t, s in zip(ts, ts[1:] + [None]):
        eps = eps_fn(x, torch.full((n,), t))
        x0_hat = (x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()                                   # estimate the clean point
        x = x0_hat if s is None else abar[s].sqrt() * x0_hat + (1 - abar[s]).sqrt() * eps            # jump to level s
    return x

torch.manual_seed(0); reference = spiral(4000); dist = lambda x: torch.cdist(x, reference).min(1)[0].mean()
runs = {f"DDIM, {k} steps": ddim_sample(model, 1000, k) for k in [5, 10, 20, 50]} | {"DDPM, 1000 steps": ddpm_sample(model, 1000)[-1]}
plot(runs.values(), [f"{k}\nmean distance from data {dist(v):.3f}" for k, v in runs.items()])
```

The same network, with 50 calls instead of 1000, gives almost the same spiral. With 5 or 10 it is not enough.

### 7.2 The trilemma (slide 50)

*Xiao et al., 2022, [arXiv:2112.07804](https://arxiv.org/abs/2112.07804)*

!fig[50 0.04 0.3 0.51 0.93] Each family has two of the three properties.

| | Quality | Speed | Diversity |
|---|---|---|---|
| GAN | ✓ | ✓ | ✗ mode collapse |
| VAE | ✗ blurry | ✓ | ✓ |
| Diffusion | ✓ | ✗ many steps | ✓ |

**Why does diffusion have good diversity?** It is trained with a likelihood bound, so every training image counts, as in the VAE. **Why is it not blurry?** In the VAE a single decoding must average over many possible images. Here each step makes only a small decision, and the next steps refine it.

### 7.3 The U-Net (slides 51–52)

!fig[51 0.2 0.27 0.8 0.62] Input: noisy image and time. Output: the noise, with the same size as the image.

*The U-Net was created for medical segmentation: Ronneberger et al., 2015, [arXiv:1505.04597](https://arxiv.org/abs/1505.04597).*

!fig[52 0.2 0.28 0.75 0.885] The original U-Net: down on the left, up on the right, with skip connections.

| Choice | Why |
|---|---|
| **Encoder–decoder** | input and output have the same size; at low resolution each unit sees a large part of the image |
| **Skip connections** | bring the fine details directly to the output. The noise is different in each pixel, so precision is essential |
| **Self-attention** at low resolution | connects distant parts of the image. Only there, because its cost grows with the square of the number of positions (Lecture 12) |
| **Time $t$**: Fourier features → MLP → added to every residual block | the same network must behave differently with much noise and with little noise |

### 7.4 Paper: DiT (2023, slides 53–54)

*Peebles & Xie, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)*

**The question.** Is the U-Net really necessary, or can a Transformer do it, as ViT did for classification?

!fig[54 0.15 0.3 0.85 0.8] The latent image is cut into patches, which become tokens. On the right, the block and its variants.

**How.** Work in the latent space of Section 9. Cut the noisy latent into **patches**, as in ViT, apply Transformer blocks, and go back to the shape of the image.

**How does the condition enter (time and class)?** The best way was **adaLN-Zero**: the condition produces the **scale and shift** of the layer normalization, the same idea as AdaIN in StyleGAN. It also produces a factor that multiplies each residual branch, initialized at **zero**: at the beginning every block is the identity, so training is stable.

**The improvement.** FID 2.27 on ImageNet 256×256. Above all, it **scales**: the larger the model (more layers, smaller patches), the better the images.

---
## 8. Conditioning and guidance

### 8.1 Paper: Classifier guidance (2021, slides 56–58)

*Dhariwal & Nichol, "Diffusion Models Beat GANs", [arXiv:2105.05233](https://arxiv.org/abs/2105.05233)*

**The problem.** We want an image of a chosen class $c$.

**The idea.** Use Bayes' rule:

$$\log p(x_t\mid c)=\log p(x_t)+\log p(c\mid x_t)-\log p(c)$$

Take the gradient with respect to $x_t$. The last term does not depend on $x_t$ and **disappears**. Add a scale $s$:

$$\tilde s(x_t,c)=\underbrace{\nabla_{x_t}\log p(x_t)}_{\text{diffusion model: "be realistic"}}+s\cdot\underbrace{\nabla_{x_t}\log p_\phi(c\mid x_t)}_{\text{classifier: "look like class }c\text{"}}$$

In practice, at each step the mean is shifted by $s\,\Sigma\,\nabla_{x_t}\log p_\phi(c\mid x_t)$.

- $s=1$: the exact conditional distribution.
- $s>1$: more typical and sharper images, but **less varied**. It is like sampling from $p(x)\,p(c\mid x)^s$: the power makes the classifier more decisive.

!fig[58 0.06 0.56 0.52 0.765] Class "corgi" with an unconditional model. Left, s = 1 (FID 33). Right, s = 10 (FID 12).

**The improvement.** With this and a better U-Net, diffusion surpassed GANs on ImageNet. **The limit:** it needs an extra classifier, and a normal one does not work, because it must be trained on **noisy images**.

### 8.2 Paper: Classifier-free guidance (2022, slides 59–60)

*Ho & Salimans, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)*

**The idea.** Obtain the classifier **from the diffusion model itself**. By Bayes' rule again:

$$\nabla\log p(c\mid x_t)=\nabla\log p(x_t\mid c)-\nabla\log p(x_t)$$

Put this in the formula of classifier guidance:

$$\boxed{\tilde s(x_t,c)=\nabla\log p(x_t)+s\cdot\big(\nabla\log p(x_t\mid c)-\nabla\log p(x_t)\big)}$$

**In words:** look at the difference between "with the condition" and "without", and **exaggerate** it.

**How do we get both with one network?** In training, with a small probability $p_{uncond}$ (0.1–0.2 works well), replace $c$ with an empty token $\varnothing$. The same network learns both predictions.

!fig[60 0.02 0.3 0.635 0.64] Training: the only difference is line 3, where the condition is sometimes removed.

**In sampling,** call the network twice and combine:

$$\tilde\epsilon=(1+w)\,\epsilon_\theta(x_t,c)-w\,\epsilon_\theta(x_t,\varnothing)$$

> **Careful: the slides use two scales.** Slide 59 uses $s$, slide 60 uses $w$. They are the same formula with $s=1+w$: expand $\epsilon_\varnothing+s(\epsilon_c-\epsilon_\varnothing)=s\,\epsilon_c-(s-1)\,\epsilon_\varnothing$. So "no extra guidance" is $s=1$ but $w=0$.

**Advantages:** no classifier, and it works with any condition, also **text**. It is used in Stable Diffusion, DALL·E 2 and Imagen. **Cost:** two network calls for each step.

```python
# [Written for these notes: classifier-free guidance on two overlapping classes]
def two_classes(n):
    c = torch.randint(1, 3, (n,)); return torch.stack([(2 * c - 3.) * 0.8, torch.zeros(n)], 1) + 0.6 * torch.randn(n, 2), c
torch.manual_seed(0); cond = NoisePredictor(classes=2); train(cond, two_classes, 4000)       # c is dropped 10% of the time

def guided(s):                                                                                # we ask for class 2, centred in +0.8
    return lambda x, t: cond(x, t) + s * (cond(x, t, torch.full_like(t, 2)) - cond(x, t))
runs = {s: ddim_sample(guided(s), 1000, 50) for s in [0, 1, 2, 4]}
plot(runs.values(), [f"s = {s} (w = {s - 1})\nmean {x[:, 0].mean():.2f}, std {x[:, 0].std():.2f}" for s, x in runs.items()])
```

With $s=0$ the condition is ignored and both classes appear. With $s=1$ we get the true class (centre 0.8, std 0.6). With larger $s$ the points move **away from the other class** and become **less varied**: more fidelity, less diversity.

---
## 9. Latent diffusion

### Paper: Latent Diffusion / Stable Diffusion (2022, slides 61–64)

*Rombach et al., [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)*

**The problem.** Diffusion on pixels is very expensive: the network works on the whole image, for many steps. And most of the bits describe **details that we do not even perceive**.

**The idea.** Separate two tasks:

1. An **autoencoder** removes the imperceptible details (compression).
2. The **diffusion model** works in the small latent space, on the content.

!fig[61 0.42 0.3 0.95 0.77] Pink: the pixels. Green: the latent space, where diffusion happens. Right: the conditions, which enter by cross-attention.

| Phase | What happens |
|---|---|
| **Encode** | a VAE, trained before and then frozen: 512×512×3 → 64×64×4, that is **48 times fewer values** |
| **Diffuse** | training and sampling on $z$ |
| **Decode** | a single pass, at the end |

**Why is the result not blurry, as with a VAE?** The compression is light, and the autoencoder is trained with a perceptual and an adversarial loss. Its KL has a very small weight, because it does not need to generate: the diffusion model does that.

**How does the text enter?** Through **cross-attention** (Lecture 12):

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\Big(\frac{QK^\top}{\sqrt d}\Big)V,\qquad Q\text{ from the image},\quad K,V\text{ from the text}$$

!fig[63 0.25 0.65 0.7 0.94] Cross-attention: image ↔ words. Self-attention: image ↔ image.

1. A **frozen** text encoder (for example CLIP) turns the prompt into one vector for each token.
2. **Self-attention** between the positions of the image keeps it coherent.
3. **Cross-attention**: each position of the image asks "which words concern me?" and takes information from them.
4. The text is also the condition $c$ of **classifier-free guidance**.

**The improvement.** Much lower cost of training and sampling, with similar quality, and a general way to add conditions. It made text-to-image possible on a normal graphics card.

> **Say it at the oral.** Stable Diffusion = a VAE that compresses + a U-Net that denoises in the latent space + text by cross-attention + classifier-free guidance.

---
## 10. Applications (slides 65–69)

!fig[65 0.05 0.28 0.98 0.9] Palette: the same method extends a panorama, colours a photo and completes an image.

| Work | Task | Idea |
|---|---|---|
| **Palette** ([2021](https://arxiv.org/abs/2111.05826)) | colorization, inpainting, uncropping, JPEG restoration | diffusion **conditioned on the input image**; one method for all the tasks, like pix2pix but without a discriminator |
| **Video Diffusion** ([2022](https://arxiv.org/abs/2204.03458)) | video | a 3D U-Net with attention divided into **space** and **time**; trained on images and videos together |
| **DreamFusion** ([2022](https://arxiv.org/abs/2209.14988)) | text → 3D | no 3D data: a 3D model is optimized until its 2D views **please a text-to-image model** |
| **MM-Diffusion** ([2022](https://arxiv.org/abs/2212.09478)) | audio + video | two coupled denoising networks, which keep sound and image synchronized |

---
## 11. Comparison and limits

| | GAN | VAE | Diffusion |
|---|---|---|---|
| Training | unstable, a game | stable | **stable**, a squared error |
| Quality | high | blurry | **high** |
| Diversity | low | good | **good** |
| Sampling | 1 step | 1 step | **many steps** |
| Likelihood | none | bound | bound (exact with the ODE) |
| Latent | small | small | as large as the input |

**Limits of diffusion:** slow sampling, high cost of training, and guidance reduces the variety. **To evaluate** the models, FID, IS, precision and recall are used, as for GANs (Lecture 13). *(The outline of the slides mentions "evaluation and limitations", but there is no section about them; this summary comes from the other slides and from Lecture 13.)*

---
## 12. Exam practice

<details><summary><b>1. Explain the idea of diffusion models.</b></summary>

A fixed forward process adds Gaussian noise in many steps until the image is pure noise. A network learns the reverse process, removing a little noise at each step. To generate, start from noise and apply the network many times.
</details>

<details><summary><b>2. Write the forward process and its closed form. Why is the closed form useful?</b></summary>

q(x_t | x_{t−1}) = N(√(1−β_t) x_{t−1}, β_t I). With α_t = 1 − β_t and ᾱ_t the product of the α: x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε. It gives any noisy step in one shot, so in training we can pick a random t.
</details>

<details><summary><b>3. Why is the reverse step Gaussian, and why do we need many steps?</b></summary>

If each forward step adds very little noise, the reverse step is also approximately Gaussian, so a mean and a variance are enough. With few large steps this is no longer true.
</details>

<details><summary><b>4. How do we get from the likelihood to the simple loss?</b></summary>

Multiply and divide by q, apply Jensen: we get an upper bound on −log p(x_0), which splits into L_T (constant), the L_{t−1} and L_0. Each L_{t−1} is a KL between two Gaussians, that is a distance between means. Writing the mean in terms of the noise, it becomes a distance between true and predicted noise. Dropping the weights gives E‖ε − ε_θ(x_t, t)‖².
</details>

<details><summary><b>5. Describe the training and sampling algorithms.</b></summary>

Training: take an image, a random t and a random ε, build x_t, predict ε, squared error. Sampling: x_T ~ N(0, I); for t = T…1, subtract the scaled predicted noise, divide by √α_t, and add a little new noise, except at the last step.
</details>

<details><summary><b>6. What is the relation with VAEs?</b></summary>

It is a hierarchical VAE with a fixed encoder (adding noise), latents as large as the data, and the same decoder network reused at every step. Both are trained with the ELBO.
</details>

<details><summary><b>7. What is the score, and how is it related to the noise?</b></summary>

The gradient of log p(x) with respect to x: the direction of higher density. s_θ(x_t, t) = −ε_θ(x_t, t)/√(1−ᾱ_t), so predicting the noise and learning the score are the same thing up to a known scale.
</details>

<details><summary><b>8. What is the difference between the reverse SDE and the probability-flow ODE?</b></summary>

They have the same distribution at every time. The SDE is random. The ODE removes the noise and halves the score term: it is deterministic, invertible, can use fewer steps, and gives a latent code for each image.
</details>

<details><summary><b>9. What is DDIM?</b></summary>

A sampler for an already trained DDPM. It estimates x_0 and jumps directly to a much lower noise level, without adding noise. It needs 20–50 steps instead of 1000.
</details>

<details><summary><b>10. Compare classifier guidance and classifier-free guidance.</b></summary>

Both push the sample towards the condition and exchange diversity for fidelity. The first uses the gradient of a classifier trained on noisy images. The second uses one network trained with and without the condition, and amplifies the difference of the two predictions: ε̃ = (1+w) ε(x, c) − w ε(x, ∅).
</details>

<details><summary><b>11. How does Stable Diffusion work?</b></summary>

A VAE compresses the image into a small latent. The diffusion model works on the latent, so it is much cheaper. The text, encoded by a frozen encoder, enters the U-Net by cross-attention, with classifier-free guidance. At the end the decoder gives the image.
</details>

<details><summary><b>12. Why a U-Net? What does DiT change?</b></summary>

The output has the same size as the input, the skip connections keep the details, and attention at low resolution gives global context. DiT replaces it with a Transformer on latent patches, with time and class injected through adaptive layer normalization. It scales better.
</details>

<details><summary><b>13. What is the generative trilemma?</b></summary>

Quality, speed and diversity: GANs lack diversity, VAEs lack quality, diffusion lacks speed. Fast samplers such as DDIM and latent diffusion reduce the last problem.
</details>

---
## Sources

**Papers opened while writing:** [Sohl-Dickstein et al.](https://arxiv.org/abs/1503.03585), [DDPM](https://arxiv.org/abs/2006.11239), [Improved DDPM](https://arxiv.org/abs/2102.09672), [NCSN](https://arxiv.org/abs/1907.05600), [Score SDE](https://arxiv.org/abs/2011.13456), [DDIM](https://arxiv.org/abs/2010.02502), [Trilemma](https://arxiv.org/abs/2112.07804), [U-Net](https://arxiv.org/abs/1505.04597), [DiT](https://arxiv.org/abs/2212.09748), [Classifier guidance](https://arxiv.org/abs/2105.05233), [Classifier-free guidance](https://arxiv.org/abs/2207.12598), [Latent diffusion](https://arxiv.org/abs/2112.10752), [Palette](https://arxiv.org/abs/2111.05826), [Video Diffusion](https://arxiv.org/abs/2204.03458), [DreamFusion](https://arxiv.org/abs/2209.14988), [MM-Diffusion](https://arxiv.org/abs/2212.09478).

**Cited as on the slides, not opened:** Feller 1949; Anderson 1982; DPM-Solver and Heun samplers.

**Further reading:** Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 18.

**Code:** no course lab covers diffusion models, so all the cells were written for these notes.
