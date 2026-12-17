<!-- slides: Lec14_VAE.pdf -->
# Lecture 14: Autoencoders and Variational Autoencoders

**The story of the lecture in five lines**

1. An **autoencoder** compresses the input into a small code and rebuilds it. It learns useful features without labels, but it **cannot generate**: its latent space has holes.
2. A **VAE** maps each input to a **distribution**, not to a point, and keeps all these distributions near a simple prior. So we can sample from the prior and decode.
3. The likelihood is intractable, so we maximize a **lower bound** (ELBO) = reconstruction − KL.
4. The **reparameterization trick** lets the gradient pass through the sampling.
5. **VQ-VAE** uses **discrete** codes: an image becomes a grid of tokens, and a second model learns to generate them.

| Symbol | Meaning |
|---|---|
| $x$, $\hat x$ | input and reconstruction |
| $z$ | code, or latent variable |
| $p_\theta(z)$ | **prior**: what we assume about $z$ before seeing $x$; here $\mathcal N(0,I)$ |
| $p_\theta(x\mid z)$ | **decoder**, parameters $\theta$ |
| $p_\theta(z\mid x)$ | **true posterior**: which $z$ could have produced $x$. Unknown |
| $q_\phi(z\mid x)$ | **encoder**, parameters $\phi$: our approximation of the posterior |
| $J$ | number of latent dimensions |

---
## 1. Autoencoders

### 1.1 The idea (slides 5–8)

!fig[8 0.52 0.28 0.9 0.95] The encoder compresses x into z. The decoder rebuilds x from z.

$$\mathcal L(x,\hat x)=\lVert x-\hat x\rVert_2^2$$

No labels are needed: **the input is its own target**. If $z$ is smaller than $x$ (the *bottleneck*), the network cannot copy. It must keep only what matters, such as pose, shape and light, and throw away the rest.

### 1.2 A linear autoencoder is PCA (slide 9)

!fig[9 0.2 0.5 0.8 0.86] Two-dimensional data, one-dimensional code. Linear: a straight line. Non-linear: a curve.

With a linear encoder, a linear decoder and squared error, the best solution spans the **same subspace as PCA** (Bourlard & Kamp, 1988). The reason is that both look for the projection on a flat space that loses the least squared error. *(The subspace is the same, but the axes may differ: the autoencoder has no reason to make them orthogonal or ordered.)*

With non-linearities the data can be followed along a **curved** surface (a *manifold*). So an autoencoder is a non-linear generalization of PCA.

### 1.3 How it is built (slides 10–11)

- **Encoder:** once a layer with a sigmoid, then deep networks, then CNNs for images.
- **Decoder:** the mirror of the encoder. To go from a small map to a large one it uses **transposed convolutions**:

!fig[11 0.08 0.28 0.85 0.87] Transposed convolution: the output (green) is larger than the input (blue).

A transposed convolution puts zeros between the input values (left, stride 2) and around them, then applies a normal convolution. Its output size is $N_{out}=(N-1)S-2P+K$, the inverse of the formula of Lecture 8. It is **not** the inverse of the convolution: it restores the size, not the values.

### 1.4 What is it for? (slide 12)

1. Train the autoencoder on many images **without labels**.
2. Throw away the decoder.
3. Put a small classifier on top of the encoder, and fine-tune it with the few labels we have.

### 1.5 How to prevent copying (slides 13–15)

If $z$ is as large as $x$, the network can learn the identity: perfect reconstruction, useless features. Three remedies:

| Type | How | Why it works |
|---|---|---|
| **Undercomplete** | $\dim z<\dim x$ | there is no room to copy |
| **Sparse** | $\mathcal L=\lVert x-\hat x\rVert_2^2+\lambda\lVert z\rVert_1$ | $z$ can be large, but L1 (Lecture 7) keeps most units at zero |
| **Denoising** (Vincent et al., 2008) | corrupt $x$, rebuild the **clean** version | copying would copy the noise too |

!fig[15 0.18 0.32 0.8 0.57] Denoising autoencoder: noisy input, clean target.

To remove the noise, the network must know what clean data look like: it must learn the structure of the data.

### 1.6 Why an autoencoder cannot generate (slide 16)

!fig[16 0.18 0.3 0.82 0.82] Inside a cluster we get a digit. In a gap between clusters we get an ambiguous shape.

Could we take a random $z$ and decode it? No, for two reasons:

1. We don't know **how the codes are distributed**, so we don't know where to sample.
2. There are **holes**. The loss says nothing about points where no training image falls.

The VAE solves both.

---
## 2. Variational autoencoders

### Paper: Auto-Encoding Variational Bayes (2014, slides 18–36)

*Kingma & Welling, [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)*

### 2.1 The model (slides 20–23)

Imagine that each image is produced in two steps:

1. Draw a latent $z$ from a simple **prior**, $z\sim p_\theta(z)=\mathcal N(0,I)$. *(Smile, head position, light...)*
2. Draw the image from the **decoder**, $x\sim p_\theta(x\mid z)$.

$$p_\theta(x)=\int p_\theta(z)\,p_\theta(x\mid z)\,dz$$

To know how probable an image is, we must add up **all** the $z$ that could have produced it, each with its weight.

**Why can a simple Gaussian be enough?** Because the decoder is a neural network, so it can transform a Gaussian into a very complicated distribution. It is the same idea as the generator of a GAN.

### 2.2 The obstacle (slides 24–26)

We would like to train with **maximum likelihood**: choose $\theta$ so that the training data have high $p_\theta(x)$. But:

- **The integral is intractable.** There is no formula, and with many dimensions we cannot try all the $z$. Almost all of them would give $p_\theta(x\mid z)\approx0$, so random sampling is hopeless.
- **The posterior is intractable too**, because its denominator is that same integral:
$$p_\theta(z\mid x)=\frac{p_\theta(x\mid z)\,p_\theta(z)}{p_\theta(x)}$$

If we knew the posterior, we would know which few $z$ matter for each $x$.

**The idea.** Train a **second network**, the encoder $q_\phi(z\mid x)$, to **approximate the posterior**:

!fig[27 0.06 0.27 0.98 0.8] Both networks output the mean and the variance of a Gaussian. Then we sample.

| | Autoencoder | VAE |
|---|---|---|
| Encoder output | a **point** $z$ | a **distribution**: $\mu_\phi(x)$ and $\sigma_\phi(x)$ |
| Latent space | free | close to $\mathcal N(0,I)$ |
| Can it generate? | no | **yes** |

### 2.3 The lower bound, step by step (slide 28)

This is the main derivation of the lecture. Each step is simple.

**Step 1.** $\log p_\theta(x)$ does not contain $z$, so taking the average over $z$ changes nothing:
$$\log p_\theta(x)=\mathbb E_{z\sim q_\phi(z\mid x)}\big[\log p_\theta(x)\big]$$

**Step 2.** Bayes' rule, written as $p_\theta(x)=\dfrac{p_\theta(x\mid z)p_\theta(z)}{p_\theta(z\mid x)}$:
$$=\mathbb E_z\Big[\log\frac{p_\theta(x\mid z)\,p_\theta(z)}{p_\theta(z\mid x)}\Big]$$

**Step 3.** Multiply by 1 to bring in the encoder:
$$=\mathbb E_z\Big[\log\frac{p_\theta(x\mid z)\,p_\theta(z)}{p_\theta(z\mid x)}\cdot\frac{q_\phi(z\mid x)}{q_\phi(z\mid x)}\Big]$$

**Step 4.** The logarithm of a product is a sum. Group the terms:
$$=\mathbb E_z[\log p_\theta(x\mid z)]-\mathbb E_z\Big[\log\frac{q_\phi(z\mid x)}{p_\theta(z)}\Big]+\mathbb E_z\Big[\log\frac{q_\phi(z\mid x)}{p_\theta(z\mid x)}\Big]$$

**Step 5.** The last two are Kullback–Leibler divergences, by definition $D_{KL}(q\Vert p)=\mathbb E_q[\log\frac qp]$:

$$\log p_\theta(x)=\underbrace{\mathbb E_z[\log p_\theta(x\mid z)]-D_{KL}\big(q_\phi(z\mid x)\Vert p_\theta(z)\big)}_{\text{ELBO: we can compute it}}+\underbrace{D_{KL}\big(q_\phi(z\mid x)\Vert p_\theta(z\mid x)\big)}_{\text{we cannot compute it, but it is }\ge0}$$

**Step 6.** A KL divergence is never negative. If we drop the last term, what remains is a **lower bound** (*Evidence Lower BOund*):

$$\boxed{\log p_\theta(x)\ \ge\ \mathbb E_{z\sim q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-D_{KL}\big(q_\phi(z\mid x)\,\Vert\,p_\theta(z)\big)}$$

By pushing up the lower bound we push the likelihood up from below. The distance between the two is exactly the last KL: **the better the encoder approximates the posterior, the tighter the bound**.

### 2.4 The meaning of the two terms (slide 29)

| Term | Asks for | Alone it would give |
|---|---|---|
| **Reconstruction** $\mathbb E_z[\log p_\theta(x\mid z)]$ | from $z$ we must be able to rebuild $x$ | a normal autoencoder, with holes |
| **Regularization** $-D_{KL}(q_\phi(z\mid x)\Vert p(z))$ | every code must be near $\mathcal N(0,I)$ | all the images with the same code: no information |

The two **pull in opposite directions**:

!fig[33 0.04 0.28 0.98 0.9] Reconstruction only: groups and holes. KL only: everything mixed. Both: organised groups, close to a Gaussian.

**Why do the holes disappear?** Each image is now a small *cloud*, so nearby points must decode to similar images. The KL keeps the clouds near the centre and prevents them from shrinking to points, so they **overlap** and fill the space.

**The reconstruction term is a normal loss:** if $p_\theta(x\mid z)$ is a Gaussian with fixed variance, $-\log p_\theta(x\mid z)$ is the **squared error** (Lecture 4) up to constants. If it is a Bernoulli, it is the binary cross-entropy.

### 2.5 The reparameterization trick (slides 30–31)

**The problem.** Between encoder and decoder we **sample** $z\sim\mathcal N(\mu,\sigma^2)$. Sampling is not a differentiable function of $\mu$ and $\sigma$, so the gradient stops there and the encoder does not learn:

!fig[30 0.04 0.48 1 0.83] The gradient reaches the decoder but not the encoder.

**The solution.** Write the same random variable in another way, with the randomness **outside**:

$$z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,\qquad\epsilon\sim\mathcal N(0,I)$$

!fig[31 0.04 0.48 1 0.93] Now the noise is an input, and the gradient reaches the encoder.

$z$ has exactly the same distribution as before. But now it is a **deterministic, differentiable** function of $\mu$ and $\sigma$, with $\partial z/\partial\mu=1$ and $\partial z/\partial\sigma=\epsilon$. The noise $\epsilon$ is like an additional input: it has no parameters, so no gradient is needed there.

### 2.6 The final loss (slide 32)

For one input (to be **minimized**, hence the signs):

$$\mathcal L(x)=-\frac1L\sum_{l=1}^L\log p_\theta(x\mid z^{(l)})+D_{KL}\big(q_\phi(z\mid x)\Vert\mathcal N(0,I)\big)$$

The KL between two Gaussians has a formula:

$$D_{KL}=\frac12\sum_{j=1}^J\big(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\big)$$

**How to read it:** $\mu_j^2$ pushes the mean to 0. The part $\sigma_j^2-\log\sigma_j^2-1$ has its minimum, 0, at $\sigma_j=1$: it grows if $\sigma$ becomes large **and** if it goes to 0. So the total is zero only for $\mu=0,\ \sigma=1$, that is, when the code is exactly the prior.

**One training step**

1. The encoder computes $\mu$ and $\log\sigma^2$
2. Draw $\epsilon\sim\mathcal N(0,I)$
3. $\sigma=\exp(\frac12\log\sigma^2)$ and $z=\mu+\sigma\odot\epsilon$
4. Decode and compute the loss
5. Backpropagate through decoder **and** encoder

**Why $\log\sigma^2$?** A network can output any number, but a variance must be positive. The exponential guarantees it, and it is numerically stable. **Why $L=1$?** With a mini-batch that is large enough (100 in the paper) the noise averages out.

```python
# [Written for these notes: checking the two key formulas]
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.distributions import Normal
torch.manual_seed(0)

mu, logvar = torch.tensor([0.8, -0.3]), torch.tensor([-1.0, 0.4]); sigma = (0.5 * logvar).exp()
z = mu + sigma * torch.randn(1_000_000, 2)
mc = (Normal(mu, sigma).log_prob(z) - Normal(0., 1.).log_prob(z)).sum(1).mean()      # definition: E_q[log q - log p]
print(f"KL by simulation: {mc:.3f}   by formula: {0.5 * (mu**2 + sigma**2 - logvar - 1).sum():.3f}")

m, s = torch.tensor(0.8, requires_grad=True), torch.tensor(0.5, requires_grad=True)
print("ordinary sampling has a gradient:      ", Normal(m, s).sample().requires_grad)
z = m + s * torch.randn(1_000_000); (z ** 2).mean().backward()                       # E[z^2] = mu^2 + sigma^2
print(f"reparameterized: d/dmu = {m.grad:.2f} (exact 2*mu = 1.60), d/dsigma = {s.grad:.2f} (exact 2*sigma = 1.00)")
```

> **Say it at the oral.** We cannot compute the likelihood, so we maximize a lower bound: reconstruction minus the KL between the encoder and the prior. The gap is the KL between the encoder and the true posterior. The reparameterization z = μ + σ⊙ε moves the randomness outside, so the gradient reaches the encoder.

---
### 2.7 AE and VAE side by side

The images are discs, squares and crosses of different sizes. The same network is trained with and without the variational part. Then we decode **random** codes.

```python
# [Written for these notes]
def shapes(n, size=16):
    y = torch.randint(0, 3, (n,)); r = (2.5 + 3 * torch.rand(n))[:, None, None]
    yy, xx = torch.meshgrid(torch.arange(size) - 7.5, torch.arange(size) - 7.5, indexing="ij")
    disc, square = torch.sigmoid(2 * (r - (xx**2 + yy**2).sqrt())), torch.sigmoid(2 * (r - torch.maximum(xx.abs(), yy.abs())))
    cross = torch.sigmoid(2 * (1.2 - torch.minimum(xx.abs(), yy.abs()))) * square
    return torch.where((y == 0)[:, None, None], disc, torch.where((y == 1)[:, None, None], square, cross)).flatten(1), y

class VAE(nn.Module):
    def __init__(self, J=2, n=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(256, n), nn.ReLU(), nn.Linear(n, n), nn.ReLU(), nn.Linear(n, 2 * J))     # mu and log sigma^2
        self.dec = nn.Sequential(nn.Linear(J, n), nn.ReLU(), nn.Linear(n, n), nn.ReLU(), nn.Linear(n, 256))

def train(variational, steps=3000):
    torch.manual_seed(0); m = VAE(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(steps):
        x, _ = shapes(128); mu, logvar = m.enc(x).chunk(2, 1)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu) if variational else mu                  # reparameterization
        loss = F.binary_cross_entropy_with_logits(m.dec(z), x, reduction="sum") / len(x)             # reconstruction
        if variational: loss = loss + 0.5 * (mu**2 + logvar.exp() - logvar - 1).sum(1).mean()        # + KL
        opt.zero_grad(); loss.backward(); opt.step()
    return m

models = {"Autoencoder": train(False), "VAE": train(True)}; X, Y = shapes(2000)
fig, axes = plt.subplots(2, 2, figsize=(11, 7), gridspec_kw={"height_ratios": [1.3, 1]})
with torch.no_grad():
    for k, (name, m) in enumerate(models.items()):
        mu = m.enc(X)[:, :2]; ax = axes[0, k]
        ax.add_patch(plt.Circle((0, 0), 2, color="gray", alpha=.2)); ax.scatter(*mu.T, c=Y, s=4); ax.set_aspect("equal"); ax.set_xlim(-5, 5); ax.set_ylim(-5, 5)
        ax.set_title(f"{name}: the codes (grey: where N(0, I) falls, within 2 std)", fontsize=9)
        torch.manual_seed(1); img = torch.sigmoid(m.dec(torch.randn(40, 2))).view(4, 10, 16, 16)
        axes[1, k].imshow(img.permute(0, 2, 1, 3).reshape(64, 160), cmap="gray"); axes[1, k].axis("off"); axes[1, k].set_title(f"{name}: random z, decoded", fontsize=9)
plt.tight_layout(); plt.show()
```

The codes of the autoencoder lie anywhere, mostly outside the grey area, so random codes give mixtures. The VAE organizes the codes around the origin, and most random codes give a clean shape. A few intermediate shapes remain, where one group passes into another.

### 2.8 Generating, and reading the latent space (slides 34–35)

**To generate,** the encoder is not needed: draw $z\sim\mathcal N(0,I)$ and decode.

!fig[35 0.555 0.28 0.95 0.95] Faces decoded on a grid: one direction changes the smile, the other the pose.

The prior has a **diagonal covariance**, so the dimensions are independent. Each one *tends* to describe a separate factor. It is a tendency, not a guarantee.

**Why are the images of a VAE blurry?** With a Gaussian decoder the loss is a squared error. If the same $z$ could correspond to several images, the best answer is their **average**, which is blurred. It is the same reason as for L1 in pix2pix. A GAN does not have this problem, because an average image would be recognised as fake.

### 2.9 Conditional VAE (slide 36)

If we have labels $y$ (a digit, an attribute), give them to both networks:

$$p_\theta(x\mid z)\to p_\theta(x\mid z,y),\qquad q_\phi(z\mid x)\to q_\phi(z\mid x,y)$$

The derivation does not change. Now we can choose **what** to generate ($y$), while $z$ describes the rest, such as the style.

---
## 3. Discrete codes

### 3.1 Paper: VQ-VAE (2017, slides 37–41)

*van den Oord, Vinyals & Kavukcuoglu, [arXiv:1711.00937](https://arxiv.org/abs/1711.00937)*

**The problem.** VAEs are blurry. And with a powerful decoder they may **ignore $z$** (*posterior collapse*): the decoder does all the work, and the KL goes to zero.

**The idea.** Make the code **discrete**: choose each vector from a limited dictionary. Many things are discrete by nature (words, phonemes, types of objects).

!fig[39 0.08 0.25 0.93 0.87] The encoder gives a grid of vectors. Each is replaced by the nearest entry of the codebook. The decoder starts from there.

**How it works**

1. **Encode:** a CNN gives a grid of vectors $z_e(x)$.
2. **Quantize:** replace each vector with the nearest entry of the **codebook** $\{e_1,\dots,e_K\}$:
$$z_q(x)=e_k,\qquad k=\arg\min_j\lVert z_e(x)-e_j\rVert_2$$
3. **Decode** from $z_q(x)$.

!fig[40 0.52 0.28 0.95 0.75] The codebook is like a palette with K colours. The image becomes a grid of numbers.

In the paper, a 128×128×3 image becomes a grid of 32×32 numbers with $K=512$: about **42 times fewer bits**.

**The training problem:** argmin has no gradient. **The solution:** the *straight-through estimator*. In the backward pass, pretend that the quantization did nothing, and **copy the gradient** from $z_q$ to $z_e$. The complete loss (from the paper; not on the slides) is

$$\mathcal L=\underbrace{-\log p(x\mid z_q(x))}_{\text{reconstruction}}+\underbrace{\lVert\mathrm{sg}[z_e(x)]-e\rVert_2^2}_{\text{moves the codebook towards the encoder}}+\underbrace{\beta\lVert z_e(x)-\mathrm{sg}[e]\rVert_2^2}_{\text{keeps the encoder near the codebook}}$$

$\mathrm{sg}$ (*stop gradient*) means "treat it as a constant", and $\beta=0.25$.

**Where is the KL?** The encoder is deterministic and, in training, the prior is uniform over the $K$ entries. So the KL is a constant, $\log K$, and can be ignored. This is why the codes cannot collapse.

**How to generate?** Random codes would give nonsense, just as random words do not make a sentence. So, **in a second phase**, train a model that learns which grids of codes are plausible: the **prior**.

**PixelCNN** does it one code at a time:

$$p(z)=\prod_ip(z_i\mid z_1,\dots,z_{i-1})$$

!fig[41 0.62 0.28 0.9 0.9] Each position depends only on those above and to its left.

It uses **masked convolutions**, the two-dimensional version of causal convolutions (Lecture 12), and a softmax over the $K$ entries. It generates one position at a time. This is slow on pixels, but acceptable on a small grid.

**The connection to remember:** *the image has become a sequence of tokens, like a text.* So all the language models, Transformers included, can be used to generate images.

```python
# [Written for these notes: quantization and the straight-through gradient]
torch.manual_seed(0)
codebook = torch.randn(5, 2); z_e = torch.randn(4, 2, requires_grad=True)
ids = torch.cdist(z_e, codebook).argmin(1)                    # the nearest entry of the codebook
z_q = codebook[ids]
z_st = z_e + (z_q - z_e).detach()                             # forward: z_q. Backward: as if it were z_e
(z_st ** 2).sum().backward()
print("tokens:", ids.tolist(), "| the decoder receives the codebook vectors:", torch.allclose(z_st, z_q, atol=1e-6))
print("gradient copied to the encoder:", torch.allclose(z_e.grad, 2 * z_q, atol=1e-6))
```

### 3.2 Paper: VQ-VAE-2 (2019, slides 42–45)

*Razavi, van den Oord & Vinyals, [arXiv:1906.00446](https://arxiv.org/abs/1906.00446)*

**The problem.** With one grid, the same codes must describe both the general shape and the small details.

!fig[43 0.18 0.2 0.85 0.62] Left: training with two levels of codes. Right: generation, from the top level to the bottom one.

**The idea: a hierarchy.** For a 256×256 image:

| Level | Grid | Describes |
|---|---|---|
| **Top** | 32×32 | global structure: shape, position |
| **Bottom** | 64×64 | local details: texture. Conditioned on the top |

**Generation:** (1) sample the top codes with a PixelCNN, which uses self-attention to see the whole grid and can be conditioned on the class; (2) sample the bottom codes given the top; (3) decode, in a single pass.

**The improvement.** Sampling codes instead of pixels is about **30 times faster**, because the codes are over 30 times smaller than the image. The quality is close to that of the best GANs of the time, with **more diversity** and without mode collapse.

---
## 4. GANs and VAEs compared (slides 46–51)

!fig[48 0.5 0.35 0.98 0.85] GANs (top) learn to move samples. Probabilistic models (bottom) learn a density.

- **GAN:** a machine that produces samples. It gives no probability.
- **VAE** (with diffusion models and normalizing flows): a model of the **distribution**. We can sample, and also ask how probable a new example is (for the VAE, only through the lower bound).

| Property | GAN | VAE | Why |
|---|---|---|---|
| Fast sampling | ✓ | ✓ | one pass through a network |
| High quality | ✓ | ✗ | the VAE averages, so it is blurry |
| Coverage of all the data | ✗ | ? | GAN: mode collapse. VAE: every training image must be rebuilt, but there is no guarantee |
| Regular latent space | ✓ | ✓ | VAE: thanks to the KL |
| Interpretable latent space | ? | ? | not by default, for either |
| Exact likelihood | n/a | ✗ | VAE: only a lower bound |
| Encoder ($x\to z$) | no | **yes** | useful as a representation |
| Training | unstable (a game) | stable (one loss) | |

**No model wins everywhere.** This is why hybrids (VQ-VAE-2) and, later, diffusion models appeared.

**Why does the VAE cover the data better?** Maximum likelihood gives a very high penalty if a real image has probability near zero, so no image can be ignored. The generator of a GAN is never told about the images it does not produce.

---
## 5. Exam practice

<details><summary><b>1. What is an autoencoder, and what is it for?</b></summary>

An encoder compresses x into z, a decoder rebuilds x, and the loss is the reconstruction error. It needs no labels. The features of the encoder can be reused for a supervised task with few labels.
</details>

<details><summary><b>2. How do we avoid learning the identity?</b></summary>

A small code (undercomplete), a sparsity penalty on z (sparse), or a noisy input with the clean one as target (denoising).
</details>

<details><summary><b>3. What is the relation with PCA?</b></summary>

With linear encoder and decoder and squared error, the code spans the same subspace as PCA. With non-linearities, it follows curved manifolds.
</details>

<details><summary><b>4. Why can't an autoencoder generate, while a VAE can?</b></summary>

The autoencoder's latent space has holes and an unknown distribution. The VAE encodes each input as a distribution and uses the KL to keep the codes near N(0, I), so a sample of the prior decodes to a plausible image.
</details>

<details><summary><b>5. Derive the ELBO.</b></summary>

log p(x) = E_q[log p(x)]. Use Bayes' rule, multiply and divide by q(z|x), and separate the logarithms: log p(x) = E_q[log p(x|z)] − KL(q(z|x) ‖ p(z)) + KL(q(z|x) ‖ p(z|x)). The last term is not computable but ≥ 0, so the first two are a lower bound.
</details>

<details><summary><b>6. What do the two terms of the loss do?</b></summary>

Reconstruction: z must contain the information needed to rebuild x. KL: the codes must stay near the prior, so the space is regular and has no holes. The first alone gives an autoencoder, the second alone gives codes without information.
</details>

<details><summary><b>7. What is the reparameterization trick, and why is it needed?</b></summary>

Sampling z ~ N(μ, σ²) blocks the gradient. Writing z = μ + σ ⊙ ε with ε ~ N(0, I) gives the same distribution, but z is now a differentiable function of μ and σ, so the encoder can be trained.
</details>

<details><summary><b>8. Why are VAE samples blurry?</b></summary>

A Gaussian likelihood corresponds to a squared error, whose best answer, when several images are possible, is their average.
</details>

<details><summary><b>9. How does VQ-VAE work?</b></summary>

The encoder gives a grid of vectors, each replaced by the nearest entry of a learned codebook. The decoder rebuilds the image. The gradient is copied through the quantization (straight-through). To generate, an autoregressive model (PixelCNN) learns the distribution of the codes.
</details>

<details><summary><b>10. What does VQ-VAE-2 add?</b></summary>

Two levels of codes: 32×32 for the global structure and 64×64 for the details, each with its own autoregressive prior. Sampling codes is about 30 times faster than pixels, and the quality is close to GANs with more diversity.
</details>

<details><summary><b>11. Compare GANs and VAEs.</b></summary>

GANs: implicit density, sharp images, unstable training, mode collapse. VAEs: explicit density (lower bound), stable training, an encoder, better coverage, but blurry images.
</details>

---
## Sources

**Papers opened while writing:** [VAE](https://arxiv.org/abs/1312.6114), [VQ-VAE](https://arxiv.org/abs/1711.00937), [VQ-VAE-2](https://arxiv.org/abs/1906.00446).

**Cited as on the slides, not opened:** Bourlard & Kamp 1988; Vincent et al. 2008; van den Oord et al. 2016 (PixelRNN/PixelCNN).

**Further reading:** Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 14 and 17. Goodfellow et al., [*Deep Learning*](https://www.deeplearningbook.org), ch. 14.

**Code:** no course lab covers VAEs, so all the cells were written for these notes.
