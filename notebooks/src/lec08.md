<!-- slides: Lec8_CNN.pdf -->
# Lecture 8: Convolutional Neural Networks

**The story of the lecture in five lines**

1. Images have **local structure**, and an object is the same wherever it appears. CNNs build both facts into the network: local connections and shared weights.
2. **AlexNet** (2012) showed that a big CNN + a lot of data + GPUs beats features designed by hand.
3. **VGG** and **GoogLeNet** went deeper with small filters, until plain networks stopped improving.
4. **ResNet** (2015) removed the barrier with one addition: $\mathcal F(\mathbf x)+\mathbf x$.
5. Later networks improve connections (DenseNet), channels (SENet) and, after Transformers, the whole recipe (ConvNeXt).

| Symbol | Meaning |
|---|---|
| $N$, or $W\times H$ | input size |
| $D_1$, $D_2$ | input and output channels (depth); $D_2$ = number of filters |
| $K$, $S$, $P$ | kernel size, stride, padding |
| $\mathbf A^k$ | the $k$-th feature map |

**Timeline of the architectures**

| Year | Network | Main idea | ILSVRC top-5 error |
|---|---|---|---|
| 1998 | LeNet-5 | conv + pooling + fully connected, trained by backprop | – |
| 2012 | AlexNet | bigger, ReLU, dropout, GPUs | 16.4% |
| 2013 | ZFNet | improve AlexNet by *looking inside it* | 14.8% (several models, 2012 test set; slide 45 shows 11.7% for the 2013 challenge) |
| 2014 | VGG | only 3×3 filters, 16–19 layers | 7.3% |
| 2014 | GoogLeNet | Inception module, 1×1 convolutions | 6.7% |
| 2015 | ResNet | skip connections, 152 layers | 3.6% |
| 2017 | DenseNet, SENet | connect all layers; weigh the channels | 2.25% (SENet) |
| 2022 | ConvNeXt | ResNet with the design of Transformers | – |

---
## 1. Motivation: the visual cortex (slides 4–13)

Images, audio and text are **locally structured**: neighbouring values are related. In a table with age, income and city, the order of the columns means nothing. In an image, the position of the pixels is everything.

A fully connected network ignores this. It also needs far too many weights: one unit on a 224×224×3 image has about 150,000.

### 1.1 What biology suggests

Objects are recognized step by step along the **ventral stream**. Going up, receptive fields get larger, features more complex, and position matters less:

| Brain | Responds to | In a CNN |
|---|---|---|
| V1 → V2 | edges, contours | first layers |
| V4 → PIT | shapes, parts | middle layers |
| AIT | whole objects, faces | last layers |

**Hubel & Wiesel (1962)** recorded single neurons in the visual cortex of cats. The neurons ignored spots of light, but fired when an **edge** with the right **orientation** moved across the screen. They found two types of cells:

!fig[11 0.6 0.3 0.96 0.8] One cell prefers one orientation. It fires only when the bar is tilted at 45°.

- **Simple cells** respond to an edge in an **exact position** ≈ a *convolution filter*
- **Complex cells** respond to the same edge **anywhere** in a larger field ≈ *pooling*

**Fukushima's Neocognitron (1980)** turned this into a network by alternating **S-cells** (extract features, shared weights) and **C-cells** (tolerate small shifts).

!fig[13 0.12 0.32 0.88 0.6] The Neocognitron already has the structure of a CNN: feature extraction (S) and shift tolerance (C), alternated.

**What was missing?** Backpropagation. The Neocognitron organized itself without labels. LeNet added supervised training of the whole network.

---
## 2. From convolution to CNNs

### 2.1 The two key properties (slides 15–17)

!fig[16 0.4 0.2 1 0.78] Each output sees only 3 inputs, and the three weights (colours) are the same everywhere.

1. **Local connectivity:** each unit sees only a small region.
2. **Weight sharing:** the same weights are used at every position.

$$z_j=\sum_{k=1}^3\theta_k\,x_{j+k-1}$$

For example $z_1=\theta_1x_1+\theta_2x_2+\theta_3x_3$ and $z_2=\theta_1x_2+\theta_2x_3+\theta_3x_4$: the **same** $\theta$, moved by one step. For 8 inputs and 6 outputs, that is **3 weights instead of 48**.

### 2.2 Convolution in 2D (slides 18–22)

!fig[18 0.49 0.3 1 0.92] Place the kernel on the image, multiply element by element, sum, and write one number. Then move on.

$$(F*G)[m,n]=\sum_{i=0}^{k-1}\sum_{j=0}^{k-1}F[m-i,\,n-j]\,G[i,j]$$

This is the mathematical definition, where the minus signs flip the kernel. Deep learning libraries use **plus** signs, as in the formula of the conv layer (slide 24):

$$z_{i,j}=\sum_{k,l=1}^K\theta_{k,l}\,x_{i+k-1,\,j+l-1}$$

Strictly speaking this is *cross-correlation*. It makes no difference, because the weights are learned: the network would simply learn the flipped kernel.

**How to read it.** Each output is a dot product between the kernel and a patch of the image. It is large when **the patch looks like the kernel**. A kernel is a small template, and the **feature map** says where the template is found.

> A CNN is a neural network that uses convolution instead of general matrix multiplication in at least one layer.

```python
# [Adapted from Lab 3, section 2.1: the hand-made filter, on an image drawn here]
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, matplotlib.pyplot as plt
torch.manual_seed(0)

image = torch.zeros(32, 32); image[8:24, 6:16] = 1.0                     # a bright rectangle...
yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
image[(yy - 14) ** 2 + (xx - 24) ** 2 < 25] = 0.7                         # ...and a disc
sobel_v = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])     # dark on the left, bright on the right

def my_conv2d(x, kernel):
    K = kernel.shape[0]; out = torch.zeros(x.shape[0] - K + 1, x.shape[1] - K + 1)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (x[i:i + K, j:j + K] * kernel).sum()              # dot product with one patch
    return out

maps = [my_conv2d(image, sobel_v), my_conv2d(image, sobel_v.T)]
print("same as F.conv2d:", torch.allclose(maps[0], F.conv2d(image[None, None], sobel_v[None, None])[0, 0]), "| output size:", tuple(maps[0].shape))
fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, im, t in zip(axes, [image] + maps, ["input", "vertical edges", "horizontal edges"]):
    ax.imshow(im, cmap="gray" if t == "input" else "RdBu_r", vmin=None if t == "input" else -4, vmax=None if t == "input" else 4); ax.set_title(t); ax.axis("off")
plt.show()
```

---
### 2.3 What is inside a CNN (slides 23–27)

!fig[23 0.04 0.3 0.62 0.85] Convolution → non-linearity → pooling, repeated. Local features become global patterns.

| Step | What it does | Why |
|---|---|---|
| **Convolution** | applies learned filters | finds patterns |
| **Non-linearity** (ReLU) | element by element | without it, stacked convolutions would be one linear operation. It does not change the receptive field |
| **Pooling** | e.g. the max of each 2×2 block, stride 2 | smaller maps, less computation, tolerance to small shifts |

!fig[27 0.395 0.4 1 0.78] Max pooling forward (left) and backward (right).

**Backpropagation through pooling.** Pooling has no weights, so we only need to pass the gradient on to the input:

- **Max pooling:** the gradient goes **only to the maximum**. The other values did not affect the output, so they get zero.
- **Average pooling:** the gradient is **divided equally** among the pooled values.

### 2.4 Engineered vs learned features (slides 28–30)

!fig[28 0.38 0.12 0.96 0.95] Before 2012 (left) only the classifier was trained. In a CNN (right) everything is.

**SIFT** (Lowe, 2004) was the best-known feature designed by hand: oriented filters → spatial pooling → normalization. The steps are **the same as in a CNN stage**. The difference is that a person chose the filters, while a CNN learns them for the task, and stacks many stages.

---
## 3. The convolutional layer in detail (slides 32–37)

### 3.1 Filters and volumes

!fig[32 0.45 0.35 1 0.85] Each filter sees a small region in space, but the **whole depth** of the input.

- One filter has size $K\times K\times D_1$ and gives **one** 2D map.
- $D_2$ filters give $D_2$ maps, stacked in a volume.

**Number of parameters** (a classic question):

$$\#\text{params}=D_2\,(K\cdot K\cdot D_1+1)$$

The $+1$ is the bias. Example from slide 36: 2 filters of 3×3×3 give $2(27+1)=56$. **The image size does not appear.**

### 3.2 Output size

$$\boxed{N_{out}=\left\lfloor\frac{N+2P-K}{S}\right\rfloor+1}$$

**Where it comes from.** With padding, the input has $N+2P$ positions. The first kernel covers $K$ of them, so $N+2P-K$ remain. We can make $\lfloor(N+2P-K)/S\rfloor$ steps of size $S$. The $+1$ counts the first position.

!fig[33 0.5 0.2 0.95 0.85] Stride 2: the kernel jumps two positions, so a 5×5 input gives a 2×2 output.

- **Stride $S$:** the step size. $S=2$ halves the map.
- **Padding $P$:** zeros around the border. Without it every layer shrinks the map. **"Same"** padding, $P=(K-1)/2$ with $S=1$, keeps the size; **"valid"** means $P=0$.

| $N$ | $K$ | $S$ | $P$ | Output |
|---|---|---|---|---|
| 6 | 3 | 1 | 0 | 4 |
| 8 | 3 | 1 | 0 | 6 |
| 32 | 3 | 1 | 1 | 32 |
| 32 | 3 | 2 | 1 | 16 |

```python
# [Adapted from Lab 3, section 2.2]
n_params = lambda m: sum(p.numel() for p in m.parameters())
x = torch.randn(128, 3, 32, 32)
for kw in [dict(out_channels=2), dict(out_channels=2, stride=2, padding=1)]:
    conv = nn.Conv2d(3, kernel_size=3, **kw)
    print(kw, "-> parameters:", n_params(conv), " output:", tuple(conv(x).shape))
conv = nn.Conv2d(3, 64, 3, padding=1); n_in, n_out = 3 * 32 * 32, 64 * 32 * 32
print(f"3x32x32 -> 64x32x32: convolution {n_params(conv):,} parameters, fully connected {n_in * n_out + n_out:,}")
```

### 3.3 Equivariance and invariance (slide 37)

Two words that are easy to confuse:

- **Equivariant:** if the input shifts, the output **shifts with it**. This is *convolution*: the cat moved, so its activation moved too.
- **Invariant:** if the input shifts, the output **does not change**. This is what a classifier needs, and *pooling* provides a little of it.

CNNs are only **partly** invariant. Small shifts are absorbed, but large ones can still change the output.

```python
# [Written for these notes, following the experiment of Lab 3, section 1: train on the left, test on the right]
def shapes(n, left=None, size=28):
    """Noisy images with one shape (0 square, 1 cross, 2 triangle). left=True/False limits the half where it appears."""
    X, y = 0.3 * torch.randn(n, 1, size, size), torch.randint(0, 3, (n,)); pos = []
    for i in range(n):
        r = torch.randint(1, size - 10, (1,)).item()
        lo, hi = (1, size - 10) if left is None else ((1, 6) if left else (14, size - 10))
        c = torch.randint(lo, hi, (1,)).item(); p = torch.zeros(9, 9)
        if y[i] == 0: p[0], p[-1], p[:, 0], p[:, -1] = 1, 1, 1, 1
        if y[i] == 1: p[4], p[:, 4] = 1, 1
        if y[i] == 2: p[-1] = 1; p[torch.arange(9), torch.arange(9)] = 1; p[:, 0] = 1
        X[i, 0, r:r + 9, c:c + 9] += 1.5 * p; pos.append((r, c))
    return X, y, pos

def train(model, X, y, steps=300, lr=2e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr); hist = []
    for _ in range(steps):
        i = torch.randint(0, len(X), (64,)); loss = F.cross_entropy(model(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(loss.item())
    return hist

@torch.no_grad()
def acc(model, X, y): model.eval(); a = (model(X).argmax(1) == y).float().mean().item(); model.train(); return a

torch.manual_seed(0)
Xl, yl, _ = shapes(3000, left=True); Xl_t, yl_t, _ = shapes(1000, left=True); Xr, yr, _ = shapes(1000, left=False)
mlp = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 3))
cnn = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 3))
for name, m in [("MLP", mlp), ("CNN", cnn)]:
    train(m, Xl, yl, steps=500)
    print(f"{name}: {n_params(m):>7,} parameters | shapes on the left (as in training): {acc(m, Xl_t, yl_t):.0%} | on the right (never seen): {acc(m, Xr, yr):.0%}")
```

> **Say it at the oral.** Convolution is equivariant to translation because the same filter is applied everywhere. Pooling adds a limited invariance.

---
## 4. LeNet and AlexNet

### 4.1 LeNet-5 (1998, slide 40)

*LeCun, Bottou, Bengio & Haffner, Proc. IEEE 1998*

!fig[40 0.05 0.5 0.5 0.82] Two stages of convolution and subsampling, then fully connected layers.

It was the first successful CNN, used to read handwritten digits on bank checks: conv 5×5 → pooling → conv 5×5 → pooling → fully connected layers, with about 60,000 parameters. The activations were tanh-like and the pooling was an average. **All the filters are learned by backpropagation.**

**A pattern used by almost every CNN since:** going deeper, the spatial size goes **down** and the number of channels goes **up**. We lose *where* and gain *what*.

---
### 4.2 Paper: AlexNet (2012, slides 41–45)

*Krizhevsky, Sutskever & Hinton, NeurIPS 2012*

**The problem.** CNNs had existed for decades but were thought not to scale to real photos. The best ImageNet systems used hand-designed features.

!fig[42 0.35 0.4 1 0.75] AlexNet: 5 convolutional and 3 fully connected layers, split on two GPUs.

**The idea.** The structure of LeNet, but much bigger: 60 million parameters and 650,000 units. Three things made it possible:

| | LeNet | AlexNet |
|---|---|---|
| Data | tens of thousands of digits | 1.2 million photos, 1000 classes |
| Compute | CPU | 2 GPUs, 5–6 days |
| Tricks | tanh | **ReLU, dropout, augmentation** |

**Training details to remember** (slide 43)

- SGD, batch 128, momentum 0.9, weight decay 0.0005
- Learning rate 0.01, divided by 10 when the validation error stops improving
- Dropout 0.5 on the fully connected layers, where most of the parameters are
- Random crops and horizontal flips
- At test time, average over 10 patches: 4 corners + centre, and their reflections

**Why ReLU?** tanh saturates, so its gradient vanishes for large inputs. ReLU does not saturate on the positive side. A 4-layer CNN reaches 25% training error on CIFAR-10 **six times faster**:

!fig[44 0.38 0.08 1 0.9] ReLU (solid) against tanh (dashed).

**The improvement.** Top-5 error from 26% to **16.4%**. (*Top-5*: the answer is correct if the right class is among the first five guesses.) From then on every winner was a CNN:

!fig[45 0.36 0.28 1 0.78] The ImageNet challenge, year by year.

### 4.3 Transferable features (slides 46–50)

The 4096 values of the second-to-last layer of AlexNet are a good description of *any* image, not only of the 1000 training classes.

!fig[46 0.37 0.25 1 0.8] t-SNE of the features. In low layers classes are mixed (left), in high layers they form groups (right).

**t-SNE** places high-dimensional points in 2D, keeping **neighbours** close. Long distances in the plot are not reliable.

- **DeCAF** (Donahue et al., 2014): features trained on ImageNet objects also separate *scenes*. Deeper layers work better.
- **CNN features off-the-shelf** (Razavian et al., 2014): a **linear classifier on generic CNN features** beats many specialized systems.
- **Fine-grained recognition** (e.g. species of birds): generic features help, but the best result combines them with a model of the parts (DPD + DeCAF₆: 64.96%, against 58.75% for DeCAF₆ alone).

This is the beginning of **transfer learning**: train once on a large dataset, reuse everywhere.

---
## 5. Visualizing CNNs

### 5.1 Paper: ZFNet and the deconvnet (2013, slides 52–57)

*Zeiler & Fergus, [arXiv:1311.2901](https://arxiv.org/abs/1311.2901)*

**The problem.** AlexNet worked, but nobody knew why. Improving it was trial and error.

**The idea.** Take one activation and go **back to the pixels** to see which pattern caused it.

!fig[54 0 0.4 0.5 0.95] The deconvnet (left) reverses each step of the convnet (right).

**How it works.** Keep one activation, set all the others in the layer to zero, then repeat:

1. **Unpool.** Max pooling cannot be inverted, because it throws values away. So in the forward pass we record *where* each maximum was (the **switches**) and put the value back there.
2. **Rectify.** Apply ReLU, to keep the maps positive.
3. **Filter.** Convolve with the **transposed** filters.

It is a probe: **nothing is trained**.

**What they saw:** layer 2 responds to corners and colours, layer 3 to textures, layer 4 to parts (dog faces, legs), layer 5 to whole objects. This is the *hierarchy of features*, as in the visual cortex.

!fig[55 0.04 0.27 0.96 0.67] Layers 3, 4 and 5: reconstructions and the image patches that activate them.

**The improvement.** The pictures showed problems in AlexNet's first layers, so the first filters went from 11×11 with stride 4 to **7×7 with stride 2**. Top-5 error: **15.4% → 14.8%**. Visualization became a tool to *design* networks.

**Occlusion test.** Cover part of the image with a grey square, move it around and watch the probability of the correct class:

!fig[56 0.39 0.2 1 0.78] When the object is covered, the probability of the class falls (blue).

The network really looks at the object, not only at the background.

### 5.2 Adversarial examples (slide 58)

!fig[58 0.38 0.32 1 0.75] A tiny perturbation turns a "panda" (57.7%) into a "gibbon" (99.3%).

A perturbation we cannot see changes the prediction completely. It is not random noise: it is computed from the **gradient of the loss with respect to the pixels**, in the direction that increases the loss. High accuracy does not mean that the network sees as we do.

### 5.3 Class model visualization (slide 59)

*Simonyan, Vedaldi & Zisserman, 2014.* Which image would the network call a perfect "dalmatian"?

$$I^\star=\arg\max_I\;S_c(I)-\lambda\lVert I\rVert_2^2$$

We use gradient **ascent on the image**; the weights are frozen. $S_c$ is the score of class $c$ **before the softmax** (with the probability, we could also increase it by lowering the other classes). The L2 term prevents extreme pixel values.

### 5.4 Paper: CAM (2016, slide 60)

*Zhou et al., [arXiv:1512.04150](https://arxiv.org/abs/1512.04150)*

**The problem.** Which region of the image made the network choose this class?

!fig[60 0.36 0.28 1 0.78] The class weights are used to combine the last feature maps.

**How it works.** The network must end with **global average pooling (GAP)** and one linear layer. GAP gives one number per map, $F_k=\frac1Z\sum_{i,j}A^k_{ij}$, so the score is

$$S_c=\sum_kw_k^cF_k=\frac1Z\sum_{i,j}\underbrace{\sum_kw_k^cA^k_{ij}}_{\text{the heat map}}$$

Swapping the two sums shows that the score is the average of a map. That map tells how much **each position** contributed to class $c$.

**Limit.** Networks with fully connected layers (AlexNet, VGG) must be modified and **retrained**.

### 5.5 Paper: Grad-CAM (2017, slides 61–63)

*Selvaraju et al., [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)*

!fig[62 0.1 0.3 0.9 0.7] Average the gradients to get one weight per map, then combine the maps.

**The idea.** Get the weights from the **gradients**, not from a special layer:

$$\alpha_k^c=\frac1Z\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}},\qquad L^c=\mathrm{ReLU}\Big(\sum_k\alpha_k^c\,\mathbf A^k\Big)$$

- $\alpha_k^c$: how important map $k$ is for class $c$. If increasing the map increases the score, the weight is positive.
- **Why ReLU?** We only want the regions with a *positive* influence on the class. Negative pixels probably belong to other classes.
- **Why the last conv layer?** It has the best compromise between meaning and position.

**The improvement.** It works on **any** CNN, with no retraining. With GAP + linear it gives the same as CAM, up to a constant, so it is a *generalization*. It is also **class-specific**: the "cat" and "dog" maps of the same image differ (slide 61).

**Guided Grad-CAM** (slide 63) multiplies this coarse map by guided backpropagation, a sharp map of the pixels, to get both precision and class.

```python
# [Written for these notes: Grad-CAM in a few lines, on a CNN trained with shapes anywhere in the image]
torch.manual_seed(1)
Xa, ya, _ = shapes(3000); train(cnn, Xa, ya, steps=500)
Xt, yt, pos = shapes(200); print(f"accuracy on new images: {acc(cnn, Xt, yt):.0%}")
features, head = cnn[:8], cnn[8:]                          # up to the last conv + ReLU, and the rest

def grad_cam(x, c):
    A = features(x[None]).detach().requires_grad_(True)    # last feature maps A^k
    head(A)[0, c].backward()                               # gradient of the class score
    alpha = A.grad.mean(dim=(2, 3), keepdim=True)          # average over space: one weight per map
    L = F.relu((alpha * A).sum(1, keepdim=True))           # weighted sum, then ReLU
    return F.interpolate(L, size=28, mode="bilinear", align_corners=False)[0, 0].detach()

fig, axes = plt.subplots(1, 5, figsize=(13, 2.9))
for i, ax in enumerate(axes):
    ax.imshow(Xt[i, 0], cmap="gray"); ax.imshow(grad_cam(Xt[i], yt[i]), cmap="jet", alpha=0.45)
    r, c = pos[i]; ax.add_patch(plt.Rectangle((c - .5, r - .5), 9, 9, fill=False, ec="white", lw=1.5))
    ax.set_title(["square", "cross", "triangle"][yt[i]]); ax.axis("off")
plt.suptitle("Grad-CAM (white box = true position, never given to the network)", y=1.04); plt.show()
```

> **Say it at the oral.** CAM needs global average pooling and uses the weights of the classifier. Grad-CAM replaces them with averaged gradients, so it works on any CNN.

---
## 6. Going deeper

### 6.1 Paper: VGG (2014, slides 65–67)

*Simonyan & Zisserman, [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)*

**The question.** What is the effect of depth, if everything else stays simple?

!fig[66 0.37 0.28 1 0.78] VGG has the same structure as AlexNet, but is deeper.

**The idea.** Use **only 3×3 convolutions** (stride 1) and 2×2 max pooling, and double the channels after each pooling: 64 → 128 → 256 → 512.

**Why 3×3? This is the key argument of the paper.** Two 3×3 layers see a 5×5 region, and three see 7×7:

!fig[67 0.49 0.05 0.83 0.57] One output of the second 3×3 layer depends on a 5×5 area of the input.

With $C$ input and output channels:

| | Receptive field | Parameters | ReLUs |
|---|---|---|---|
| One 7×7 layer | 7×7 | $49C^2$ | 1 |
| **Three 3×3 layers** | 7×7 | $3\cdot9C^2=27C^2$ | **3** |

Same region, **fewer parameters** (the 7×7 needs 81% more) and **more non-linearities**.

**The improvement.** 7.3% top-5 error; second place in classification and first in localisation in 2014.

**Limits.** 133–144 million parameters, most of them in the first fully connected layer ($7\cdot7\cdot512\cdot4096\approx103$ million). Beyond 19 layers there was no more gain.

---
### 6.2 Paper: GoogLeNet and Inception (2014, slides 68–71)

*Szegedy et al., [arXiv:1409.4842](https://arxiv.org/abs/1409.4842)*

**The problem.** Larger networks overfit and cost too much. And which filter size should we choose, if objects can be small or large?

!fig[69 0.36 0.22 1 0.82] The Inception module: four parallel paths, joined along the channels.

**The idea.** Don't choose: **use all the sizes in parallel** (1×1, 3×3, 5×5 and pooling) and concatenate the results.

**The trick: 1×1 convolutions.** A 5×5 convolution on many channels is very expensive. So first reduce the channels with a 1×1 convolution:

!fig[70 0.08 0.08 0.92 0.9] A 1×1 filter looks at one pixel and mixes all its channels.

A 1×1 convolution does not look at neighbours. It is a small fully connected layer across channels, applied at each pixel. Example with 192 input channels and 32 output channels:

- Direct 5×5: $5\cdot5\cdot192\cdot32=153{,}600$ weights
- 1×1 to 16 channels, then 5×5: $192\cdot16+5\cdot5\cdot16\cdot32=15{,}872$ weights, about **10 times fewer**

**Two other choices**

- **Global average pooling** instead of the large fully connected layers, which hold most parameters.
- **Auxiliary classifiers:** two small classifiers in the middle of the network, whose losses are added with weight 0.3. They bring gradient to the early layers and are removed at test time.

**The improvement.** 6.67% top-5 error with **22 layers** and, according to the paper, **12 times fewer parameters** than AlexNet. (The slide says 4 million against 60 million.)

**With batch normalization** (slide 71) the same accuracy is reached in **14 times fewer steps**, because BN allows higher learning rates (Lecture 6).

### 6.3 Paper: Rethinking Inception (2015, slides 72–73)

*Szegedy et al., [arXiv:1512.00567](https://arxiv.org/abs/1512.00567)*

**Four design principles:** (1) avoid bottlenecks, reduce the size gradually; (2) more activations make features easier to separate; (3) reduce the channels before spatial aggregation, little is lost; (4) balance width and depth.

!fig[73 0.04 0.1 0.95 0.83] Left: 5×5 becomes two 3×3. Centre: n×n becomes 1×n and n×1. Right: wider module.

**The idea: factorize.**

- 5×5 → two 3×3: $25$ vs $9+9=18$ weights, **28% fewer**
- 3×3 → 1×3 then 3×1: $9$ vs $6$, **33% fewer**. With $n\times n$ we go from $n^2$ to $2n$

---
## 7. Residual networks

### 7.1 Paper: ResNet (2015, slides 75–80)

*He, Zhang, Ren & Sun, [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)*

**The problem: degradation.** Deeper plain networks become worse, **on the training set too**:

!fig[77 0.12 0.2 0.88 0.62] Left: the plain 34-layer network is worse than the 18-layer one. Right: with residual blocks the order is reversed.

- It is **not overfitting**, because the training error is also higher.
- It is **not vanishing gradients** in the simple sense: they used batch normalization, and the authors verified that the gradients have healthy norms.
- It is an **optimization** problem. A good solution exists: copy the 18-layer network and let the extra layers compute the identity. SGD does not find it.

**The idea.** If the identity is hard to learn, **give it for free**:

!fig[76 0.38 0.27 0.828 0.75] The residual block: the input skips two layers and is added to their output.

$$\mathbf y=\mathcal F(\mathbf x)+\mathbf x$$

Let $\mathcal H(\mathbf x)$ be the function we want. The layers learn only the **difference** (*residual*) $\mathcal F(\mathbf x)=\mathcal H(\mathbf x)-\mathbf x$. If the best thing to do is nothing, it is enough to push $\mathcal F$ to zero, which is much easier than learning the identity with a stack of non-linear layers.

**Why it works: three views**

1. **Gradient highway.** Differentiate the block:
$$\frac{\partial\mathbf y}{\partial\mathbf x}=\frac{\partial\mathcal F}{\partial\mathbf x}+\mathbf I$$
Through many blocks we multiply terms $(\mathbf I+\dots)$ and not just small matrices, so there is always a direct path to the first layers.
2. **Implicit ensemble** (Veit et al., 2016). Each block can be crossed or skipped, so $n$ blocks give $2^n$ paths of different lengths:

!fig[79 0.48 0.1 0.85 0.93] Three residual blocks and their $2^3$ paths.

3. **Smoother loss landscape** (Li et al., 2018):

!fig[80 0.39 0.28 0.95 0.76] The loss surface without skip connections (left) and with them (right).

**Details: when the size changes** (slide 78). To add $\mathbf x$ and $\mathcal F(\mathbf x)$, their shapes must match. When the channels increase, the shortcut uses a 1×1 convolution, $\mathbf y=\mathcal F(\mathbf x)+\mathbf W_s\mathbf x$.

**The bottleneck block** (used from 50 layers up) saves computation: 1×1 **reduces** (256 → 64), 3×3 works on 64 channels, 1×1 **restores** (64 → 256).

!fig[78 0.375 0.25 1 0.8] The bottleneck block.

**The improvement.** 152 layers, 8 times deeper than VGG but with lower complexity. An ensemble reached **3.57%** top-5 error and won ILSVRC 2015. Skip connections are now in almost every deep network, Transformers included.

```python
# [Block from Lab 3, section 5.1; the small experiment on shapes is written for these notes]
class Block(nn.Module):
    """Two 3x3 conv layers with BatchNorm and ReLU. With skip=True it becomes a residual block: relu(F(x) + x)."""
    def __init__(self, c, skip):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.conv2, self.bn2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.skip = skip
    def forward(self, x):
        out = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))       # this is F(x)
        if self.skip: out = out + x                                       # the skip connection
        return F.relu(out)

def net(blocks, skip, c=12):
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(1, c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                         *[Block(c, skip) for _ in range(blocks)], nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 3))

plt.figure(figsize=(7, 3.2))
for blocks in [3, 20]:
    for skip in [False, True]:
        m = net(blocks, skip); h = train(m, Xa, ya, steps=250, lr=3e-3)
        smooth = np.convolve(h, np.ones(15) / 15, mode="valid")
        plt.plot(smooth, "-" if skip else "--", c="teal" if blocks == 3 else "tab:orange", label=f"{'residual' if skip else 'plain'}, {2 * blocks + 2} layers")
plt.xlabel("step"); plt.ylabel("training loss"); plt.legend(fontsize=8); plt.title("Depth hurts the plain network, not the residual one"); plt.show()
```

**The same experiment at full size** (Lab 3, section 5, CIFAR-10): plain-56 ends at about 14% test error against 10% for plain-20. With skip connections the order is reversed: about 7% for ResNet-56 and 9% for ResNet-20. ResNet-56 and plain-56 have the same number of parameters.

### 7.2 Pre-activation ResNet (2016, slide 81)

*He et al., [arXiv:1603.05027](https://arxiv.org/abs/1603.05027)*

!fig[81 0.48 0.15 0.88 0.95] Original block (left) and pre-activation block (right).

In the original block, a ReLU *after the addition* sits on the shortcut path. Moving BN and ReLU **before** the convolutions leaves the path completely clean:

$$\mathbf x_{l+1}=\mathbf x_l+\mathcal F(\mathbf x_l)\quad\Rightarrow\quad\mathbf x_L=\mathbf x_l+\sum_{i=l}^{L-1}\mathcal F(\mathbf x_i)$$

Any deep layer is an earlier one **plus** a sum, so the signal and the gradient travel directly between any two layers. This made it possible to train a network with 1001 layers.

### 7.3 Variants (slide 82)

- **Wide ResNet** ([2016](https://arxiv.org/abs/1605.07146)): very deep networks gain little for each added layer (*diminishing feature reuse*). **Fewer layers with more channels** work better: a 16-layer wide network beats thousand-layer ones, and is faster because GPUs like wide operations.
- **ResNeXt** ([2016](https://arxiv.org/abs/1611.05431)): split each block into parallel branches with the same structure, then sum. The number of branches is the **cardinality**, a third dimension next to depth and width.

---
### 7.4 Paper: DenseNet (2017, slides 83–84)

*Huang, Liu, van der Maaten & Weinberger, [arXiv:1608.06993](https://arxiv.org/abs/1608.06993)*

!fig[83 0.4 0.08 1 0.97] In a dense block, every layer receives the maps of all the previous ones.

**The idea.** Connect each layer to **all** the following ones, by **concatenating** instead of adding:

$$\mathbf x_\ell=H_\ell([\mathbf x_0,\mathbf x_1,\dots,\mathbf x_{\ell-1}])$$

With $L$ layers there are $L(L+1)/2$ connections.

| | ResNet | DenseNet |
|---|---|---|
| Combination | **sum** | **concatenation** |
| Earlier features | mixed in the sum | kept, and reused |

**Why it has fewer parameters.** Each layer can read all the earlier features, so it does not have to learn them again. It only adds $k$ new maps (*growth rate*, e.g. $k=12$). Every layer is also close to the loss, so gradients flow well.

**DenseNet-BC** controls the size: **B**ottleneck (1×1 before each 3×3) and **C**ompression (the transition layers between blocks keep a fraction $\theta=0.5$ of the channels).

**Limit.** Keeping all the maps takes a lot of memory in training.

---
### 7.5 Paper: SENet (2017, slide 85)

*Hu, Shen & Sun, [arXiv:1709.01507](https://arxiv.org/abs/1709.01507)*

**The problem.** A convolution treats all channels equally, but for a given image some matter more.

!fig[85 0.38 0.38 0.94 0.66] Squeeze (one number per channel), excitation (one weight per channel), scale.

1. **Squeeze:** global average pooling summarizes channel $c$ in one number, $z_c=\frac1{HW}\sum_{i,j}u_c(i,j)$
2. **Excitation:** a small network gives a weight between 0 and 1 to each channel: $\mathbf s=\sigma(\mathbf W_2\,\mathrm{ReLU}(\mathbf W_1\mathbf z))$. The hidden layer is 16 times smaller, to save parameters.
3. **Scale:** multiply each channel by its weight, $\tilde{\mathbf u}_c=s_c\,\mathbf u_c$

**Why a sigmoid and not a softmax?** Several channels may be important at the same time, so they should not compete.

**The improvement.** It can be added to any network at little cost. It won ILSVRC 2017 with 2.25% top-5 error, about 25% better than the 2016 winner. It is a form of **attention** on the channels.

```python
# [Written for these notes]
class SE(nn.Module):
    def __init__(self, c, r=16):
        super().__init__(); self.fc = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c), nn.Sigmoid())
    def forward(self, u):
        s = self.fc(u.mean(dim=(2, 3)))          # squeeze, then excitation
        return u * s[:, :, None, None]           # scale
u = torch.randn(2, 64, 8, 8); print("same shape:", SE(64)(u).shape == u.shape, "| extra parameters:", n_params(SE(64)), "| a 3x3 conv with 64 channels:", n_params(nn.Conv2d(64, 64, 3)))
```

### 7.6 Lessons learned (slide 86)

1. **Convolutions:** local, shared, few parameters.
2. **Small filters:** repeated 3×3 are enough; larger ones at most in the first layer.
3. **1×1 convolutions** to reduce or expand channels.
4. **Skip connections** create many paths.
5. **No large fully connected layers:** global average pooling is enough.
6. **Batch normalization** regularizes, so less dropout and L2 are needed.

---
### 7.7 Paper: ConvNeXt (2022, slides 88–89)

*Liu et al., [arXiv:2201.03545](https://arxiv.org/abs/2201.03545)*

**The problem.** From 2020 Vision Transformers beat CNNs. Is it because of **attention**, or because of the **other choices** made with it?

!fig[89 0.39 0.28 1 0.78] Left: ConvNeXt against Transformers. Right: the Swin, ResNet and ConvNeXt blocks.

**The idea.** Start from ResNet-50 and change it **one step at a time**, following Swin Transformer, without using attention:

| Change | Copied from Transformers |
|---|---|
| Modern training (AdamW, more epochs, strong augmentation) | the ViT recipe |
| First layer 4×4 with stride 4 | "patchify" |
| **Depthwise** convolutions: one filter per channel | attention mixes positions, separately for each channel |
| Inverted bottleneck (wide in the middle) | the MLP of the Transformer block |
| Kernel **7×7** | larger receptive field |
| GELU, fewer activations, fewer norms, **LayerNorm** | the Transformer block |

**The result.** ResNet-50 goes from 76.1% to 78.8% **with the training recipe alone**, and to 82.0% at the end of all the steps, above Swin-T (81.3%) with similar computation.

**The message.** Much of the advantage of Transformers came from training and design, not only from attention.

---
## 8. Regularization for CNNs (slides 90–94)

**Why does plain dropout work badly on feature maps?** Neighbouring positions carry almost the same information. If one value is dropped, its neighbours still give it away. So we must remove **whole regions**.

!fig[93 0.42 0.25 1 0.58] Dropout removes scattered points (centre). DropBlock removes a connected region (right).

| Method | What it does | Where |
|---|---|---|
| **Cutout** ([2017](https://arxiv.org/abs/1708.04552)) | covers a random square (16×16 on CIFAR-10) | input |
| **SpatialDropout** | drops whole channels | feature maps |
| **DropBlock** ([2018](https://arxiv.org/abs/1810.12890)) | drops connected square regions | feature maps |
| **CutMix** ([2019](https://arxiv.org/abs/1905.04899)) | replaces the square with a piece of another image | input and labels |

**Why it works.** If the head of the dog is hidden, the network must also learn the legs and the tail. DropBlock brings ResNet-50 from 76.51% to **78.13%** top-1 on ImageNet.

**CutMix.** Cutout wastes pixels, since the square carries no information. CutMix fills it with another image and mixes the labels too:

$$\tilde{\mathbf x}=\mathbf M\odot\mathbf x_A+(\mathbf 1-\mathbf M)\odot\mathbf x_B,\qquad\tilde{\mathbf y}=\lambda\,\mathbf y_A+(1-\lambda)\,\mathbf y_B$$

$\mathbf M$ is a binary mask: 1 keeps image $A$, 0 uses $B$. $\lambda\sim U(0,1)$ is the fraction of the **area** that belongs to $A$. So the box has sides $W\sqrt{1-\lambda}$ and $H\sqrt{1-\lambda}$, whose product is exactly $(1-\lambda)WH$.

!fig[94 0.49 0.3 0.94 0.9] Mixup, Cutout and CutMix on a dog and a cat.

**The improvement.** +2.3% on ImageNet classification, and better localization, where Mixup and Cutout help less or even hurt.

```python
# [Written for these notes]
def cutmix(xA, xB, lam):
    H, W = xA.shape[-2:]; h, w = int(H * (1 - lam) ** .5), int(W * (1 - lam) ** .5)
    cy, cx = np.random.randint(H), np.random.randint(W)
    y1, y2, x1, x2 = max(cy - h // 2, 0), min(cy + h // 2, H), max(cx - w // 2, 0), min(cx + w // 2, W)
    out = xA.clone(); out[..., y1:y2, x1:x2] = xB[..., y1:y2, x1:x2]
    return out, 1 - (y2 - y1) * (x2 - x1) / (H * W)     # the box may be cut by the border: recompute lambda
np.random.seed(0)
_, lam = cutmix(torch.zeros(1, 32, 32), torch.ones(1, 32, 32), 0.6)
print(f"label: {lam:.2f} for A, {1 - lam:.2f} for B")
```

---
## 9. Exam practice

<details><summary><b>1. Why use convolutions instead of fully connected layers for images?</b></summary>

Local connectivity uses the fact that nearby pixels are related. Weight sharing uses the fact that a pattern is useful everywhere. The result is far fewer parameters, independent of the image size, and equivariance to translation.
</details>

<details><summary><b>2. Output size and parameters of a conv layer?</b></summary>

Output: floor((N + 2P − K)/S) + 1. Parameters: D₂·(K·K·D₁ + 1). Example: 2 filters 3×3 on 3 channels have 56 parameters, for any image size.
</details>

<details><summary><b>3. Equivariance or invariance?</b></summary>

Equivariance: the output moves with the input (convolution). Invariance: the output does not change (pooling, for small shifts). CNNs are only partly invariant.
</details>

<details><summary><b>4. Why did AlexNet succeed in 2012?</b></summary>

Its structure was similar to LeNet, but it had more data (ImageNet), GPUs, and better training: ReLU, dropout and augmentation. Top-5 error went from 26% to 16.4%.
</details>

<details><summary><b>5. Why does VGG use only 3×3 filters?</b></summary>

Three 3×3 layers have the receptive field of one 7×7, with 27C² parameters instead of 49C² and three non-linearities instead of one.
</details>

<details><summary><b>6. What is the Inception module, and what are 1×1 convolutions for?</b></summary>

Parallel paths with filters of different sizes, concatenated. 1×1 convolutions mix the channels at each pixel. They reduce the number of channels before the expensive 3×3 and 5×5 filters, and add a non-linearity.
</details>

<details><summary><b>7. What problem does ResNet solve, and how?</b></summary>

Degradation: deeper plain networks have a higher training error, so it is an optimization problem and not overfitting. The block learns the residual F(x) and outputs F(x) + x. The identity becomes easy (F = 0), and the gradient has a direct path because the derivative is F′ + I. It can also be seen as an ensemble of 2ⁿ paths, with a smoother loss surface.
</details>

<details><summary><b>8. Compare ResNet and DenseNet.</b></summary>

ResNet adds the input to the output. DenseNet concatenates the maps of all previous layers, so features are reused and each layer adds only a few maps. It needs fewer parameters but more memory.
</details>

<details><summary><b>9. Explain CAM and Grad-CAM.</b></summary>

Both give a heat map for a class as a weighted sum of the last feature maps. CAM uses the weights of the classifier after global average pooling, so it needs that architecture. Grad-CAM uses the gradients of the class score averaged over space, then a ReLU. It works on any CNN without retraining.
</details>

<details><summary><b>10. How does the deconvnet invert max pooling?</b></summary>

It cannot be inverted exactly. The positions of the maxima (switches) are stored in the forward pass, and the values are put back there. Then come ReLU and the transposed filters.
</details>

<details><summary><b>11. Why is DropBlock better than dropout for CNNs?</b></summary>

Nearby activations are correlated, so dropping single values does not remove information. DropBlock removes whole regions and forces the network to use other parts of the object.
</details>

<details><summary><b>12. What does ConvNeXt show?</b></summary>

A pure CNN, modernized step by step with the choices of Transformers (training recipe, patchify, depthwise 7×7 convolutions, inverted bottleneck, LayerNorm, GELU), matches or beats Swin. Attention is not the only reason for the success of Transformers.
</details>

---
## Sources

**Books:** Goodfellow et al., [*Deep Learning*](https://www.deeplearningbook.org), ch. 9. Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 10–11.

**Papers opened while writing:** [ZFNet](https://arxiv.org/abs/1311.2901), [CAM](https://arxiv.org/abs/1512.04150), [Grad-CAM](https://arxiv.org/abs/1610.02391), [VGG](https://arxiv.org/abs/1409.1556), [GoogLeNet](https://arxiv.org/abs/1409.4842), [Inception v2–v3](https://arxiv.org/abs/1512.00567), [Batch normalization](https://arxiv.org/abs/1502.03167), [ResNet](https://arxiv.org/abs/1512.03385), [Pre-activation ResNet](https://arxiv.org/abs/1603.05027), [Wide ResNet](https://arxiv.org/abs/1605.07146), [ResNeXt](https://arxiv.org/abs/1611.05431), [DenseNet](https://arxiv.org/abs/1608.06993), [SENet](https://arxiv.org/abs/1709.01507), [ConvNeXt](https://arxiv.org/abs/2201.03545), [Cutout](https://arxiv.org/abs/1708.04552), [DropBlock](https://arxiv.org/abs/1810.12890), [CutMix](https://arxiv.org/abs/1905.04899).

**Cited as on the slides, not opened:** Hubel & Wiesel 1962; Fukushima 1980; LeCun et al. 1998; Krizhevsky et al. 2012; Lowe 2004; Donahue et al. 2014; Razavian et al. 2014; Goodfellow et al. 2015; Simonyan et al. 2014; Veit et al. 2016; Li et al. 2018.

**Code:** cells marked *Lab 3* come from the course labs (D. Berasi). Cells marked *Written for these notes* do not.
