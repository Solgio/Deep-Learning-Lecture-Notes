<!-- slides: Lec13_GAN.pdf -->
# Lecture 13: Generative Models – GANs

**The story of the lecture in five lines**

1. A generative model learns the **distribution of the data**, so that we can create new samples.
2. A **GAN** does it with a game: a *generator* creates fakes, a *discriminator* tries to recognise them. Both improve.
3. No formula for the probability is ever written: GANs only learn to **sample**.
4. The results are sharp, but training is **unstable** and may suffer from **mode collapse**. Better losses (LSGAN) and tricks help.
5. The variants add **control**: labels (cGAN), images (pix2pix, CycleGAN), style (StyleGAN), points (DragGAN).

| Symbol | Meaning |
|---|---|
| $p_{data}$, $p_{model}$ (or $p_g$) | distribution of the data and of the generator |
| $z\sim p(z)$ | random noise, the *latent* vector |
| $G_{\theta_g}(z)$ | generator: noise → image |
| $D_{\theta_d}(x)$ | discriminator: image → probability that it is real |

---
## 1. Generative models (slides 4–11)

| | Supervised | Unsupervised |
|---|---|---|
| Data | $(x,y)$ | only $x$ |
| Goal | learn $x\to y$ | learn the hidden structure of the data |
| Examples | classification, detection | clustering, dimensionality reduction, **density estimation** |

**Goal of a generative model:** given data from $p_{data}(x)$, learn $p_{model}(x)$ similar to it, and draw new samples.

| | Explicit density | Implicit density |
|---|---|---|
| What we get | a formula for $p_{model}(x)$, exact or approximate | only a machine that produces samples |
| Example | VAE (Lecture 14) | **GAN** |

**What are they for?** Art, super-resolution, colorization; or making synthetic data realistic, for example turning images from a video game into realistic streets to train a self-driving car (slide 10).

---
## 2. Generative Adversarial Networks

### Paper: GAN (2014, slides 12–29)

*Goodfellow et al., [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)*

**The problem.** We want to sample from a complex, high-dimensional distribution such as "photos of faces". We cannot write it, so we cannot sample from it directly.

**The idea, part 1.** Sample from something **simple** (noise) and learn a **transformation** that turns it into an image.

But what loss should we use? We don't know which image corresponds to which noise vector, so we cannot compare with a target.

**The idea, part 2.** Let **another network** be the loss.

!fig[13 0.12 0.2 0.9 0.85] The forger (generator) learns to fool the detective (discriminator), who also sees real works.

!fig[18 0.02 0.36 0.95 0.83] The generator transforms noise into images. The discriminator must tell real from fake.

### 2.1 The objective (slides 20–22)

$$\min_{\theta_g}\max_{\theta_d}\Big[\underbrace{\mathbb E_{x\sim p_{data}}\log D_{\theta_d}(x)}_{\text{real images}}+\underbrace{\mathbb E_{z\sim p(z)}\log\big(1-D_{\theta_d}(G_{\theta_g}(z))\big)}_{\text{fake images}}\Big]$$

**It is only binary cross-entropy** (Lecture 4) with label 1 for real and 0 for fake, with the sign changed.

| Player | Wants | Because |
|---|---|---|
| **D** maximizes | $D(x)\to1$ and $D(G(z))\to0$ | both logarithms go to 0, their highest value |
| **G** minimizes | $D(G(z))\to1$ | $\log(1-D(G(z)))\to-\infty$ |

$G$ appears only in the second term. And it **never sees a real image**: it learns only from the gradient that comes through $D$.

**Where does the game end?** For a fixed $G$, the best discriminator is

$$D^*(x)=\frac{p_{data}(x)}{p_{data}(x)+p_g(x)}$$

When the generator is perfect, $p_g=p_{data}$ and $D^*=\frac12$ **everywhere**: the detective can only guess. The paper proves that, with the best $D$, training $G$ means minimizing the *Jensen–Shannon divergence* between the two distributions. *(This is not on the slides, but it is a natural question.)*

### 2.2 Training: alternate the two players (slide 23)

1. **Gradient ascent on D** ($k$ steps, often 1): a batch of real images, a batch of fakes, improve $D$. $G$ is frozen.
2. **Gradient descent on G**: produce fakes, pass them through $D$, update **only** $G$.

### 2.3 The gradient problem and its solution (slides 24–26)

!fig[25 0.46 0.3 0.93 0.95] Blue: the original loss of G. Green: the one used in practice. On the x axis, D(G(z)).

At the beginning the fakes are terrible, so $D(G(z))\approx0$. There the blue curve $\log(1-D(G(z)))$ is **flat**: the generator gets almost no gradient **exactly when it needs it most**. The curve is steep only on the right, where the samples are already good.

**The solution.** Do not *minimize the probability that D is right*, but **maximize the probability that D is wrong**:

$$\max_{\theta_g}\ \mathbb E_{z\sim p(z)}\log D_{\theta_d}(G_{\theta_g}(z))$$

The goal is the same, but the curve (green, as a loss $-\log D$) is **steep on the left**. It is called the *non-saturating loss*.

**The numbers.** Let $D=\sigma(a)$, where $a$ is the logit. The gradients with respect to $a$ are:

- original: $\dfrac{d}{da}\log(1-\sigma(a))=-\sigma(a)=-D\ \to0$ when $D\to0$
- non-saturating: $\dfrac{d}{da}\big[-\log\sigma(a)\big]=-(1-D)\ \to-1$ when $D\to0$

```python
# [Written for these notes: the gradient received by G for a bad fake]
import torch, torch.nn as nn, torch.nn.functional as F
import math, matplotlib.pyplot as plt

for a0 in [-6., 0., 4.]:
    a = torch.tensor(a0, requires_grad=True); D = torch.sigmoid(a)
    g1, = torch.autograd.grad(torch.log(1 - D), a, retain_graph=True); g2, = torch.autograd.grad(-torch.log(D), a)
    print(f"D(G(z)) = {D.item():.3f}:  gradient of log(1-D) = {g1.item():+.3f}   gradient of -log D = {g2.item():+.3f}")
```

**After training** the discriminator is thrown away. To generate: sample $z$, compute $G(z)$. It is **one forward pass**, so it is very fast.

**The improvement.** Sharp samples, no need for a probability formula, trained with normal backpropagation. Next to the samples, the authors show the **nearest training image**, to prove that the network has not just memorized (slides 28–29).

> **Say it at the oral.** A GAN is a minimax game. D does binary classification real/fake, G tries to fool it. In practice G maximizes log D(G(z)), because the original loss has no gradient when the fakes are bad.

---
### 2.4 Paper: DCGAN (2016, slides 32–37)

*Radford, Metz & Chintala, [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)*

**The problem.** GANs with CNNs were very unstable.

**The idea.** Find, by many experiments, a family of architectures that trains reliably.

!fig[33 0.2 0.45 0.9 0.84] The generator: a vector of 100 numbers is projected and reshaped, then enlarged by transposed convolutions up to 64×64.

| Rule | Why |
|---|---|
| **No pooling**, only strided convolutions | the network learns its own way to reduce or enlarge |
| **No hidden fully connected layers** | fewer parameters, more stable |
| **Batch normalization** in G and D, but not in the output of G or the input of D | helps gradients; on those two layers it caused instability |
| **Leaky ReLU** in D | ReLU gives zero gradient for negative inputs, and G learns only from the gradient of D |
| ReLU in G, **tanh** at the output | images scaled to $[-1,1]$ |

**The latent space has a meaning**

!fig[37 0.14 0.18 0.88 0.87] Man with glasses − man without glasses + woman without glasses = woman with glasses.

The operations are done on the **vectors $z$**, averaged over three samples for each concept because a single one is too noisy. Moving in the latent space changes the image gradually. This suggests that the network has learned concepts, and has not memorized images.

---
## 3. Evaluating GANs (slides 38–43)

**Why is it hard?** There is no likelihood to compute, the loss does not tell the quality of the samples, and looking at images is subjective and does not reveal a lack of variety. *(Theis et al., 2016: different criteria can disagree.)*

**The solution:** compare images in the **feature space of a pre-trained network** (Inception v3).

We want two things: **quality** (each image is realistic) and **diversity** (all the types of image are covered).

### 3.1 Inception Score (2016)

*Salimans et al., [arXiv:1606.03498](https://arxiv.org/abs/1606.03498)*

$$\mathrm{IS}(G)=\exp\Big(\mathbb E_{x\sim G}\big[D_{KL}\big(p(y\mid x)\,\Vert\,p(y)\big)\big]\Big)$$

- $p(y\mid x)$: the classes that Inception sees in **one** image. We want it **concentrated** (low entropy): a recognisable object.
- $p(y)$: the average over **all** the images. We want it **uniform** (high entropy): all the classes.
- If both are true the two distributions are very different, so the KL is large. **Higher is better.** With $C$ classes it goes from 1 to $C$.

**Limits.** It **never looks at real data**. A generator that produces one perfect image for each class, or copies the training set, gets a high score.

### 3.2 Fréchet Inception Distance (2017)

*Heusel et al., [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)*

1. Pass real and generated images through Inception and take the features of one layer.
2. Describe each set with a Gaussian: mean $\mu$ and covariance $\Sigma$.
3. Compute the distance between the two Gaussians:

$$\mathrm{FID}=\lVert\mu_x-\mu_g\rVert_2^2+\mathrm{Tr}\big(\Sigma_x+\Sigma_g-2(\Sigma_x\Sigma_g)^{1/2}\big)$$

- First term: are the images similar **on average**?
- Second term: do they **vary** in the same way? It is zero when $\Sigma_x=\Sigma_g$. With mode collapse $\Sigma_g$ is too small, and the term grows.

**Lower is better.** The advantage over IS is the comparison with **real** images.

**Limits.** It needs many samples (with few it is biased) and does not detect copies of the training set.

### 3.3 Precision and recall (2019)

!fig[43 0.2 0.27 0.8 0.59] Blue: real. Red: generated. Precision: fakes inside the real region. Recall: real images inside the generated region.

- **Precision** = quality: what fraction of the **generated** images falls in the region of the real ones.
- **Recall** = diversity: what fraction of the **real** images falls in the region of the generated ones.

The regions are made of balls around each point, with radius equal to the distance of its $k$-th neighbour. FID gives one number that mixes the two problems; this tells **which** of them we have. Mode collapse = high precision, low recall.

```python
# [Written for these notes: IS and FID on simple numbers, to see what they detect]
def inception_score(p):                                                # p: (images, classes)
    return torch.exp((p * (p.clamp(min=1e-12).log() - p.mean(0).clamp(min=1e-12).log())).sum(1).mean()).item()
def fid(x, y):                                                         # x, y: (images, features)
    Sx, Sy = torch.cov(x.T), torch.cov(y.T)
    tr_sqrt = torch.linalg.eigvals(Sx @ Sy).real.clamp(min=0).sqrt().sum()       # trace of the square root
    return (((x.mean(0) - y.mean(0)) ** 2).sum() + Sx.trace() + Sy.trace() - 2 * tr_sqrt).item()

eye = torch.eye(10)
print(f"IS  sharp and varied: {inception_score(eye.repeat(50, 1)):.1f} | only one class: {inception_score(eye[:1].repeat(500, 1)):.1f} | unrecognisable images: {inception_score(torch.full((500, 10), .1)):.1f}")
torch.manual_seed(0); real_f = torch.randn(5000, 8)
print(f"FID same distribution: {fid(real_f, torch.randn(5000, 8)):.2f} | shifted mean: {fid(real_f, torch.randn(5000, 8) + 1):.2f} | collapsed (small variance): {fid(real_f, 0.1 * torch.randn(5000, 8)):.2f}")
print(f"FID same distribution but only 50 samples: {fid(real_f, torch.randn(50, 8)):.2f}  <- biased")
```

---
## 4. Why GANs are hard to train

### 4.1 The problems (slides 44–46)

- **Instability.** We are not looking for a minimum, but for an **equilibrium** between two players. The parameters may oscillate and never converge.
- **No signal of progress.** The loss of G depends on how good D is at that moment, so it does not tell us the quality of the images.
- **The balance is delicate.** If D is too strong, G gets no gradient. If it is too weak, G learns nothing useful.
- **Hyperparameters** matter a lot.

**Mode collapse**

!fig[46 0.22 0.33 0.83 0.8] The target has 8 groups. Top: a good GAN covers them. Second row: a collapsed GAN jumps from one to another.

**Why does it happen?** G is asked to fool D, and **nobody asks it to be varied**. If one image works well, G produces only that. D learns to reject it, G moves to another, and they chase each other for ever. D looks at **one image at a time**, so it cannot say "they are all the same".

### 4.2 Paper: LSGAN (2017, slides 47–52)

*Mao et al., [arXiv:1611.04076](https://arxiv.org/abs/1611.04076)*

**The problem.** Consider a fake that D classifies as *real*, but which is **far from the real data** (the stars):

!fig[49 0.5 0.3 1 0.93] The stars are on the "real" side, far from the data. With cross-entropy their loss is almost 0.

With cross-entropy, only **which side of the boundary** matters. For those fakes the loss is ≈ 0, so there is no gradient and they stay where they are.

**The idea.** Replace cross-entropy with a **squared error**. D is now a *regression* with target 1 for real and 0 for fake, with **no sigmoid** at the output:

$$L_D=\mathbb E[(D(x)-1)^2]+\mathbb E[D(G(z))^2],\qquad L_G=\mathbb E[(D(G(z))-1)^2]$$

**Why it works.** The gradient $2(D(G(z))-1)$ is zero only when D gives **exactly 1**. A sample that is "too real", with $D=5$, is penalized too. So the fakes are pulled **towards the decision boundary**, which passes near the real data.

| | Cross-entropy | Least squares |
|---|---|---|
| Penalizes | the wrong side | the **distance** from the target |
| Gradient for confident fakes | ≈ 0 | large |
| Minimizes | Jensen–Shannon divergence | Pearson $\chi^2$ divergence |

**The improvement.** Better images, more stable training, less mode collapse:

!fig[52 0.04 0.3 1 0.85] On a mixture of 8 Gaussians LSGAN finds them all. The standard GAN jumps from one to the next.

```python
# [Written for these notes: the experiment of slide 52, with a discriminator that learns 5 times more slowly]
centres = 2 * torch.stack([torch.tensor([math.cos(2 * math.pi * k / 8), math.sin(2 * math.pi * k / 8)]) for k in range(8)])
def real(n): return centres[torch.randint(0, 8, (n,))] + 0.05 * torch.randn(n, 2)
def mlp(i, o, n=128): return nn.Sequential(nn.Linear(i, n), nn.LeakyReLU(.2), nn.Linear(n, n), nn.LeakyReLU(.2), nn.Linear(n, o))

def train_gan(loss, steps=4000, seed=0, lr_g=1e-3, lr_d=2e-4):
    torch.manual_seed(seed); G, D = mlp(2, 2), mlp(2, 1); shots = []           # D gives a logit, without sigmoid
    opt_g = torch.optim.Adam(G.parameters(), lr_g, betas=(.5, .999)); opt_d = torch.optim.Adam(D.parameters(), lr_d, betas=(.5, .999))
    for step in range(steps + 1):
        fake = G(torch.randn(256, 2)); dr, df = D(real(256)), D(fake.detach())                     # 1. discriminator (G frozen)
        L_D = F.softplus(-dr).mean() + F.softplus(df).mean() if loss == "GAN" else ((dr - 1) ** 2).mean() + (df ** 2).mean()
        opt_d.zero_grad(); L_D.backward(); opt_d.step()
        d = D(fake)                                                                                # 2. generator
        L_G = F.softplus(-d).mean() if loss == "GAN" else ((d - 1) ** 2).mean()                    # softplus(-a) = -log sigmoid(a)
        opt_g.zero_grad(); L_G.backward(); opt_g.step()
        if step % 1000 == 0: shots.append(G(torch.randn(1000, 2)).detach())
    return shots

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for row, loss in zip(axes, ["GAN", "LSGAN"]):
    for k, (ax, s) in enumerate(zip(row, train_gan(loss))):
        ax.scatter(*s.T, s=2, c="teal"); ax.scatter(*centres.T, s=90, facecolors="none", edgecolors="tab:orange")
        ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{loss}, step {1000 * k}", fontsize=9)
plt.tight_layout(); plt.show()
```

*Honest remark:* I repeated this with 4 random seeds. The standard GAN collapsed in 2 of them, LSGAN in none. With equal learning rates, both covered all 8 groups. So LSGAN is **more robust**, not the only one that can work, and the instability of GANs is also a matter of luck and settings.

**Other losses** (slide 53). The best known is **WGAN** ([2017](https://arxiv.org/abs/1701.07875)): D becomes a *critic* that gives a score, and the loss estimates the *Wasserstein distance*, the cost of moving one distribution onto the other. It gives useful gradients even when the two distributions do not overlap, and its loss goes down as the quality improves. It needs a critic that changes slowly (Lipschitz), obtained by limiting the weights.

---
### 4.3 Paper: Improved techniques (2016, slides 54–57)

*Salimans et al., [arXiv:1606.03498](https://arxiv.org/abs/1606.03498)*

**1. Feature matching.** *Problem:* G looks for the single image that best fools D, and the target keeps moving. *Solution:* ask G to match the **average features** $\mathbf f$ of an intermediate layer of D:

$$\Big\lVert\mathbb E_{x\sim p_{data}}\mathbf f(x)-\mathbb E_{z\sim p(z)}\mathbf f(G(z))\Big\rVert_2^2$$

It is an average over many images, so a single perfect image is not enough. And the target (the statistics of real data) is more stable.

**2. Mini-batch discrimination.** *Problem:* D judges one image at a time and does not notice that they are all equal. *Solution:* give D an extra input $o(x)$, **how similar $x$ is to the other images of the batch**.

!fig[56 0.2 0.3 0.8 0.6] The similarity o(x) is attached to the features, before the last layer.

If G collapses, the similarity rises, D notices and penalizes it. G is forced to be varied.

**3. Virtual batch normalization.** *Problem:* with batch norm every image depends on the others in the batch, and the images of a batch become correlated (slide 57: each batch has its own colour). *Solution:* compute the statistics on a **fixed reference batch**, chosen at the start, plus the current image. It is expensive (two forward passes), so it is used only in G.

---
## 5. GAN variants: adding control

### 5.1 Conditional GAN (2014, slide 59)

*Mirza & Osindero, [arXiv:1411.1784](https://arxiv.org/abs/1411.1784)*

**The problem.** With a GAN we cannot choose **what** to generate.

**The idea.** Give the label $y$ to **both** networks:

$$\min_G\max_D\ \mathbb E_{x}[\log D(x\mid y)]+\mathbb E_{z}[\log(1-D(G(z\mid y)))]$$

!fig[59 0.6 0.28 0.98 0.9] The label enters both the generator and the discriminator.

**Why must D see it too?** Otherwise G could ignore the label: a beautiful dog would be accepted even when we asked for a cat. With $y$, D checks "is it real **and** is it a cat?".

### 5.2 Paper: pix2pix (2017, slides 60–62)

*Isola et al., [arXiv:1611.07004](https://arxiv.org/abs/1611.07004)*

**The problem.** Many tasks turn one image into another: sketch → photo, map → aerial view, day → night. Each needed its own loss.

!fig[61 0.06 0.25 0.95 0.84] One method for many tasks.

**The idea.** A conditional GAN whose condition is **an image**. The loss is learned by the discriminator:

$$G^*=\arg\min_G\max_D\ \mathcal L_{cGAN}(G,D)+\lambda\,\mathbb E\big[\lVert y-G(x,z)\rVert_1\big]$$

| Part | Role |
|---|---|
| **L1 term** | the output must be close to the true image: gets the **overall structure** right. Alone, it gives blurry images |
| **Adversarial term** | makes the **details** sharp and realistic |

**Why is L1 blurry?** When several answers are possible, the one that minimizes the average error is a kind of average of them, which looks blurred. L2 is even blurrier, and this is why they choose L1.

!fig[62 0.2 0.25 0.8 0.8] Top: the U-Net generator with skip connections. Bottom: the discriminator.

**Two architectural choices**

- **U-Net generator:** an encoder–decoder with **skip connections** between symmetric layers. Input and output share the same edges, so the fine details go straight across, without passing through the bottleneck.
- **PatchGAN discriminator:** it classifies each **70×70 patch** as real or fake, and averages the answers. L1 already takes care of the global structure, so D can focus on the details. It has fewer parameters and works on images of any size.

**Limit.** It needs **paired** images: the same scene in the two versions.

### 5.3 Text to image (2016, slides 63–64)

*Reed et al., ICML 2016.* The condition is a **sentence**, turned into a vector by a text encoder and given to both networks. D also learns to reject a real image with the **wrong description**, so G has to respect the text. **StackGAN** ([2016](https://arxiv.org/abs/1612.03242)) works in two stages: first a low-resolution sketch with shapes and colours, then a 256×256 image with details.

---
### 5.4 Paper: CycleGAN (2017, slides 65–68)

*Zhu, Park, Isola & Efros, [arXiv:1703.10593](https://arxiv.org/abs/1703.10593)*

**The problem.** Often pairs do not exist. Nobody has a photo of the exact scene that Monet painted.

!fig[66 0.12 0.3 0.8 0.8] Two sets of images, without correspondence.

**The idea.** A GAN alone only guarantees that the output *looks like* a Monet, not that it shows the **same scene**. So add a second network that goes back, and ask that **going and returning gives the original image**, as when translating a sentence to French and back to English.

!fig[67 0.46 0.3 1 0.87] The photo becomes a painting (G), then a photo again (F). The last must be equal to the first.

$$\mathcal L(G,F,D_X,D_Y)=\mathcal L_{GAN}(G,D_Y,X,Y)+\mathcal L_{GAN}(F,D_X,Y,X)+\lambda\,\mathcal L_{cyc}(G,F)$$

$$\mathcal L_{cyc}=\mathbb E_x\big[\lVert F(G(x))-x\rVert_1\big]+\mathbb E_y\big[\lVert G(F(y))-y\rVert_1\big]$$

- **Four networks:** generators $G:X\to Y$ and $F:Y\to X$, and discriminators $D_X$ and $D_Y$.
- The adversarial terms (with the LSGAN loss) put the images in the right **style**.
- The cycle term (with $\lambda=10$) keeps the **content**: if G destroyed the scene, F could not rebuild it.

**Limit.** Good for colours and textures, not for changes of shape (dog → cat).

> **Say it at the oral.** pix2pix: paired data, cGAN + L1. CycleGAN: unpaired data, two GANs + cycle consistency.

---
### 5.5 Paper: Progressive GAN (2018, slides 69–70)

*Karras et al., [arXiv:1710.10196](https://arxiv.org/abs/1710.10196)*

**The problem.** At high resolution D easily finds the defects of the fakes, so training becomes unstable.

!fig[70 0.53 0.3 0.96 0.8] G and D grow together, from 4×4 to 1024×1024.

**The idea.** Start with **4×4** images. When training is stable, add a layer to both G and D and double the resolution. Repeat up to 1024×1024. The new layers are added **gradually** (*fade-in*), so as not to disturb what has already been learned.

**Why it works.** The network first learns the general structure (pose, shape), then the details. Each step is an easy problem. It is also faster, because many iterations are done at low resolution.

### 5.6 Paper: StyleGAN (2019, slides 71–79)

*Karras, Laine & Aila, [arXiv:1812.04948](https://arxiv.org/abs/1812.04948)*

**The problem.** In a normal GAN the vector $z$ enters once, at the beginning, and we do not control what it changes. Different attributes (pose, hair, age) are mixed together (*entangled*).

!fig[72 0.4 0.08 1 0.95] Left: the traditional generator. Right: StyleGAN.

**The ingredients**

| Ingredient | What it does | Why |
|---|---|---|
| **Mapping network** | 8 fully connected layers turn $z$ into $w$ | $z$ must follow a fixed Gaussian, which forces attributes to mix. $w$ has no such constraint and separates them better |
| **Constant input** | generation starts from a learned 4×4×512 tensor | all the information about the image comes from the styles |
| **AdaIN** | $w$ controls each layer | control at every scale |
| **Noise** at each layer | random fine details | hair, freckles: the network does not have to invent randomness |
| **Style mixing** | in training, sometimes two different $w$ for different layers | layers do not become dependent on each other |
| **Bilinear upsampling** | instead of transposed convolution | avoids checkerboards |

**AdaIN: Adaptive Instance Normalization** (Huang & Belongie, [2017](https://arxiv.org/abs/1703.06868))

$$\mathrm{AdaIN}(x,y)=\sigma(y)\Big(\frac{x-\mu(x)}{\sigma(x)}\Big)+\mu(y)$$

1. **Remove** from each channel of $x$ its own mean and standard deviation (instance normalization). These statistics represent the *style*.
2. **Put** those of the style $y$ in their place.

The positions inside the map do not change, so the content stays. In the original work $y$ is another image and there are no learned parameters in AdaIN. In StyleGAN, scale and bias are computed from $w$ with a learned linear layer.

**Three levels of style** (slide 79): the first layers (4×4–8×8) control pose and face shape; the middle ones, features and hairstyle; the last ones, colours and fine structure. By taking $w$ from different images for different layers, we can mix two people.

**Noise and style have different roles:** changing the noise moves single hairs, while the person stays the same (slide 78).

**Why do checkerboards appear?** A transposed convolution places copies of the kernel on the output. If the kernel size is not a multiple of the stride, some pixels receive more contributions than others, in a regular pattern:

!fig[74 0.06 0.35 0.98 0.75] Transposed convolution (left) and the checkerboard artefacts (right).

```python
# [Written for these notes: AdaIN, and the origin of the checkerboard]
def adain(x, y):                                                  # (B, C, H, W): statistics per image and per channel
    m = lambda t: t.mean((2, 3), keepdim=True); s = lambda t: t.std((2, 3), keepdim=True)
    return s(y) * (x - m(x)) / s(x) + m(y)
torch.manual_seed(0); x, y = torch.randn(1, 2, 16, 16), 3 * torch.randn(1, 2, 16, 16) + 5; out = adain(x, y)
print("channel means    content:", x.mean((2, 3)).numpy().round(2), " style:", y.mean((2, 3)).numpy().round(2), " output:", out.mean((2, 3)).numpy().round(2))

count = lambda k: F.conv_transpose2d(torch.ones(1, 1, 5, 5), torch.ones(1, 1, k, k), stride=2)[0, 0]       # contributions per pixel
bil = F.interpolate(torch.ones(1, 1, 5, 5), scale_factor=2, mode="bilinear")[0, 0]
fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, im, t in zip(axes, [count(3), count(4), bil], ["transposed conv, kernel 3, stride 2", "transposed conv, kernel 4, stride 2", "bilinear upsampling"]):
    ax.imshow(im, cmap="gray", vmin=0, vmax=4); ax.set_title(t, fontsize=9); ax.axis("off")
plt.show()
```

**The improvement.** FID 4.40 on the new FFHQ dataset of faces at 1024×1024, about half that of the Progressive GAN baseline, and above all **control by scale**.

---
### 5.7 Paper: DragGAN (2023, slides 81–83)

*Pan et al., [arXiv:2305.10973](https://arxiv.org/abs/2305.10973)*

**The problem.** Precise editing: not "open the mouth", but "move **this** point **there**".

!fig[83 0.1 0.25 0.95 0.64] The user puts red points (start) and blue points (target). The method repeats two steps.

**The idea.** Do not change the network, change the **latent code** $w$ of a trained StyleGAN. Repeat:

1. **Motion supervision.** Optimize $w$ so that the features around the red point move a little towards the blue one.
2. **Point tracking.** The image has changed, so the point is somewhere else. Find it by looking for the **nearest neighbour** in the features of the generator.

**Why it works.** Every image produced by the generator stays on the "manifold" of realistic images. If we open the lion's mouth, the teeth appear, even though nobody drew them.

---
## 6. Summary (slide 80)

| Pros | Cons |
|---|---|
| sharp, beautiful images | unstable training |
| fast generation, one step | mode collapse |
| no probability formula needed | no likelihood, hard to evaluate |

In many applications GANs have been replaced by **diffusion models**, which are more stable and more varied, but slower because they need many steps.

| Model | Condition | Key idea |
|---|---|---|
| GAN | – | minimax game |
| DCGAN | – | rules for convolutional GANs |
| LSGAN | – | squared error |
| cGAN | label | $y$ in G and D |
| pix2pix | image, **paired** | cGAN + L1, U-Net, PatchGAN |
| CycleGAN | image, **unpaired** | cycle consistency |
| ProGAN | – | growing resolution |
| StyleGAN | style $w$ | mapping network + AdaIN + noise |
| DragGAN | points | optimize $w$ |

---
## 7. Exam practice

<details><summary><b>1. Explain how a GAN works and write the objective.</b></summary>

G turns noise into images; D gives the probability that an image is real. min over G, max over D of E[log D(x)] + E[log(1 − D(G(z)))]. We alternate a step on D and a step on G. At equilibrium p_g = p_data and D = 1/2.
</details>

<details><summary><b>2. Why is the generator loss changed in practice?</b></summary>

At the beginning D(G(z)) ≈ 0, where log(1 − D) is flat, so G receives almost no gradient. Maximizing log D(G(z)) has the same goal and gives a strong gradient when the samples are bad.
</details>

<details><summary><b>3. What is mode collapse? How can we reduce it?</b></summary>

The generator produces only a few types of samples. It happens because it is rewarded for fooling D and not for variety, and D sees one image at a time. Remedies: mini-batch discrimination, feature matching, other losses (LSGAN, WGAN).
</details>

<details><summary><b>4. What does LSGAN change?</b></summary>

It replaces cross-entropy with squared error. Fakes on the "real" side but far from the data still have a large loss, so they get a gradient that pulls them towards the data. Training is more stable.
</details>

<details><summary><b>5. Compare IS and FID.</b></summary>

IS = exp E[KL(p(y|x) ‖ p(y))]: recognisable and varied images, higher is better, but it ignores real data. FID compares mean and covariance of the Inception features of real and generated images, lower is better, and detects mode collapse better. It needs many samples.
</details>

<details><summary><b>6. What are the rules of DCGAN?</b></summary>

Strided convolutions instead of pooling, no hidden fully connected layers, batch normalization in both networks (except the output of G and the input of D), leaky ReLU in D, ReLU in G with tanh at the output.
</details>

<details><summary><b>7. Compare pix2pix and CycleGAN.</b></summary>

pix2pix needs paired images: conditional GAN plus L1 loss, U-Net generator and PatchGAN discriminator. CycleGAN works without pairs: two generators and two discriminators, with a cycle-consistency loss that asks F(G(x)) ≈ x.
</details>

<details><summary><b>8. Why combine L1 and adversarial loss in pix2pix?</b></summary>

L1 gives the correct global structure but blurry images, because it averages the possible answers. The adversarial loss makes the details sharp.
</details>

<details><summary><b>9. Describe StyleGAN.</b></summary>

A mapping network of 8 layers turns z into w, which is less entangled. The synthesis starts from a learned constant, and w controls each layer through AdaIN. Noise at each layer adds random details. Coarse layers control pose, fine layers control colours.
</details>

<details><summary><b>10. What is AdaIN?</b></summary>

It normalizes each channel of the content with its own mean and standard deviation, then applies the mean and standard deviation of the style: σ(y)·(x − μ(x))/σ(x) + μ(y).
</details>

<details><summary><b>11. What is the idea of progressive growing?</b></summary>

Start at 4×4 and add layers to G and D gradually up to 1024×1024. The network learns structure first and details later, so training is more stable and faster.
</details>

---
## Sources

**Papers opened while writing:** [GAN](https://arxiv.org/abs/1406.2661), [DCGAN](https://arxiv.org/abs/1511.06434), [Improved techniques / IS](https://arxiv.org/abs/1606.03498), [FID](https://arxiv.org/abs/1706.08500), [LSGAN](https://arxiv.org/abs/1611.04076), [WGAN](https://arxiv.org/abs/1701.07875), [cGAN](https://arxiv.org/abs/1411.1784), [pix2pix](https://arxiv.org/abs/1611.07004), [CycleGAN](https://arxiv.org/abs/1703.10593), [StackGAN](https://arxiv.org/abs/1612.03242), [Progressive GAN](https://arxiv.org/abs/1710.10196), [StyleGAN](https://arxiv.org/abs/1812.04948), [AdaIN](https://arxiv.org/abs/1703.06868), [DragGAN](https://arxiv.org/abs/2305.10973).

**Cited as on the slides, not opened:** Theis et al. 2016; Kynkäänniemi et al. 2019; Reed et al. 2016; BigGAN.

**Further reading:** Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 14–15.

**Code:** no course lab covers GANs, so all the cells were written for these notes.
