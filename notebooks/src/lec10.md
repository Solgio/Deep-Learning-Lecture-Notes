<!-- slides: Lec10_RNN.pdf -->
# Lecture 10: Recurrent Neural Networks

**The story of the lecture in five lines**

1. Text, audio and video are **sequences** of any length. A network with fixed-size inputs and outputs does not fit them.
2. An **RNN** reads one element at a time and keeps a **hidden state**, a summary of what it has seen. The same weights are used at every step.
3. It is trained with **backpropagation through time**. The gradient contains a long product with the same matrix, so it **vanishes** or explodes.
4. The **LSTM** adds a memory cell updated by *sums* and controlled by *gates*, so the gradient survives.
5. The **GRU** is a lighter version with two gates and no separate cell.

| Symbol | Meaning |
|---|---|
| $x_t,\ h_t,\ y_t$ | input, hidden state and output at step $t$ |
| $W_x,\ W_h,\ W_y$ | weights input→hidden, hidden→hidden, hidden→output |
| $e_t$, $e=\sum_te_t$ | loss at step $t$, total loss |
| $c_t$ | cell state of the LSTM |
| $f_t,\ i_t,\ o_t$ | forget, input and output gates |
| $r_t,\ z_t$ | reset and update gates of the GRU |
| $\odot$ | element-by-element product |

---
## 1. Sequential data (slides 4–20)

Until now inputs and outputs had a fixed size. How do we classify a review of 3 words and one of 300? A feedforward network would need a different number of weights for each length, and would have to learn the meaning of a word separately for each position.

**The idea:** read one word at a time and update a **memory**.

!fig[11 0.18 0.33 0.8 0.8] The hidden state summarizes the words read so far. The last one is classified.

There are four cases, and one family of models covers all of them:

!fig[20 0.03 0.36 1 0.8] The types of sequence problems.

| Type | Example | How |
|---|---|---|
| **Many-to-one** | sentiment analysis, document classification | read everything, classify the last state |
| **One-to-many** | image captioning | one input, then each output becomes the next input |
| **Many-to-many, not aligned** | machine translation | **encoder–decoder**: first read everything, then generate |
| **Many-to-many, aligned** | labelling the frames of a video | one output at each step |

In captioning, two special symbols are needed: **START** (the first input) and **STOP** (the model decides when the sentence is finished).

---
## 2. Recurrent networks (slides 22–27)

$$h_t=f_W(x_t,\,h_{t-1})$$

*New state = a function of the new input and the old state.* The function $f_W$ **is the same at every step**.

!fig[24 0.08 0.19 0.95 0.78] The same cell, unrolled over three steps.

**Why share the weights over time?**

1. The network accepts sequences of **any length**.
2. The number of parameters does not depend on the length.
3. What is learned at one position works at all positions. It is the same idea as a CNN, with time in place of space.

**Two ways to draw it:** the *rolled* graph (one cell with a loop) is compact and describes the model. The *unrolled* graph shows each step and is what we need to compute the gradients. **Unrolled, an RNN is a deep network whose layers share their weights**, with as many layers as there are steps.

**Dynamical systems.** An RNN is the same thing as a system $s^{(t)}=f(s^{(t-1)};\theta)$, where the hidden state is the state of the system and the inputs are an external signal that drives it.

---
## 3. The vanilla RNN (slides 29–33)

*Elman, "Finding structure in time", 1990*

$$h_t=\tanh\Big(W\binom{x_t}{h_{t-1}}\Big)=\tanh(W_xx_t+W_hh_{t-1}),\qquad y_t=\mathrm{softmax}(W_yh_t)$$

**Why are the two forms equal?** Put the vectors one above the other, and the two matrices side by side, $W=[W_x\ W_h]$. The matrix product then gives exactly the sum $W_xx_t+W_hh_{t-1}$:

!fig[32 0.04 0.4 1 0.9] The big matrix W is made of two blocks: one for the input, one for the previous state.

**Shapes.** With an input of size $d$ and a state of size $n$: $W_x$ is $n\times d$, and $W_h$ is $n\times n$. It is **square** because it maps a state to a state, and this is why we can multiply by it again and again.

**Why tanh?** It keeps the state in $(-1,1)$. The state is computed from itself many times: with ReLU it could grow without limits.

!fig[33 0.49 0.15 1 0.78] The unfolded network. Each output has its own error, computed with the true label.

---
## 4. Training: backpropagation through time

### 4.1 The algorithm (slides 35–36)

!fig[35 0.04 0.32 0.5 0.92] Grey: forward. Orange: the gradients go back from each loss, through all the previous steps.

1. **Unfold** the sequence into a deep feedforward network.
2. **Backpropagate** each loss $e_t$ through the graph.
3. **Accumulate.** Each copy of the shared weights receives a gradient: sum them and update **once**.

The total loss is the sum over the steps: $e=\sum_{t=1}^Te_t(y_t,y_t^*)$.

### 4.2 The gradient of $W_h$, step by step (slides 37–39)

This is the derivation most likely to be asked. We build it in three moves.

**Move 1: sum over the losses.** The derivative of a sum is the sum of the derivatives:

$$\frac{\partial e}{\partial W_h}=\sum_{t=1}^T\frac{\partial e_t}{\partial W_h}$$

**Move 2: sum over the steps where $W_h$ was used.** The loss at step $t$ depends on $W_h$ in many ways: directly through $h_t$, but also through $h_{t-1}$, $h_{t-2}$, and so on. We add up every path:

$$\frac{\partial e_t}{\partial W_h}=\sum_{k=1}^t\underbrace{\frac{\partial e_t}{\partial h_t}}_{\text{loss → state }t}\ \underbrace{\frac{\partial h_t}{\partial h_k}}_{\text{state }t\text{ → state }k}\ \underbrace{\frac{\partial^+h_k}{\partial W_h}}_{\text{effect at step }k\text{ only}}$$

The symbol $\partial^+$ is the **immediate derivative**: it treats $h_{k-1}$ as a constant. The earlier steps are already counted by the other terms of the sum, so without it we would count them twice.

**Move 3: go from $h_t$ back to $h_k$.** One Jacobian for each step:

$$\frac{\partial h_t}{\partial h_k}=\prod_{i=k+1}^t\frac{\partial h_i}{\partial h_{i-1}},\qquad\frac{\partial h_i}{\partial h_{i-1}}=\mathrm{diag}(1-h_i^2)\,W_h$$

*Where the last formula comes from:* $h_i=\tanh(a)$ with $a=W_hh_{i-1}+W_xx_i$. The derivative of tanh is $1-\tanh^2(a)=1-h_i^2$, one value for each unit, hence a diagonal matrix. The derivative of $a$ with respect to $h_{i-1}$ is $W_h$. The chain rule multiplies them.

```python
# [Written for these notes: the formula with the double sum, against autograd]
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(0); torch.set_default_dtype(torch.float64)
T, d, n, C = 6, 3, 4, 2
Wx, Wh, Wy = torch.randn(n, d), (0.6 * torch.randn(n, n)).requires_grad_(), torch.randn(C, n)
x, target = torch.randn(T, d), torch.randint(0, C, (T,))

h, loss = [torch.zeros(n)], 0
for t in range(T):
    h.append(torch.tanh(Wx @ x[t] + Wh @ h[-1]))                           # h[t+1] is the state after step t+1
    loss = loss + F.cross_entropy((Wy @ h[-1])[None], target[t][None])     # softmax + cross-entropy
loss.backward()

grad = torch.zeros(n, n)
with torch.no_grad():
    for t in range(1, T + 1):                                              # move 1: all the losses
        de_dh = Wy.T @ (F.softmax(Wy @ h[t], 0) - F.one_hot(target[t - 1], C))
        for k in range(t, 0, -1):                                          # move 2: all the states k <= t
            grad += torch.outer(de_dh * (1 - h[k] ** 2), h[k - 1])         # immediate derivative at step k
            de_dh = (torch.diag(1 - h[k] ** 2) @ Wh).T @ de_dh             # move 3: one more Jacobian
print("formula equals autograd:", torch.allclose(grad, Wh.grad))
torch.set_default_dtype(torch.float32)
```

### 4.3 The vanishing gradient (slides 40–43)

From the last loss to the first state:

$$\frac{\partial e_T}{\partial h_1}=\frac{\partial e_T}{\partial h_T}\prod_{t=2}^T\mathrm{diag}(1-h_t^2)\,W_h$$

- The derivative of tanh is **at most 1**, so each factor has norm at most $\lVert W_h\rVert$.
- If $\lVert W_h\rVert<1$ the product **shrinks exponentially**: $0.9^{50}\approx0.005$.
- If $W_h$ is large the product **may explode**. (It is not certain, because the tanh may be saturated.)

**The consequence.** The gradient is a sum over $k$, and the terms with large $t-k$ are almost zero. **The gradient does not disappear completely: what disappears is the part from distant steps.** The network learns short-term relations and ignores long-term ones.

> "The **cat**, which had already eaten all the fish on the table, **was** full." To choose *was* and not *were*, the network must remember *cat* for many steps.

**Why is it worse than in a feedforward network?** There, each layer has a different matrix, and large and small ones can compensate. An RNN multiplies by **the same** $W_h$ every time, so the effect always goes in the same direction.

| Problem | Remedy |
|---|---|
| Exploding | gradient clipping (Lecture 6), truncated BPTT |
| Vanishing | gated cells: **LSTM, GRU** |
| Cost: forward and backward on the whole sequence, with all the states in memory | truncated BPTT |

### 4.4 Truncated BPTT (slides 44–46)

!fig[45 0.06 0.35 0.96 0.68] Move forward by k₁ = 3 steps, then backpropagate through the last k₂ = 4.

**Two numbers:** $k_1$ is *how often we update*, and $k_2$ is *how far back the gradient goes*.

1. Run $k_1$ steps forward.
2. Backpropagate through the last $k_2$ steps.
3. Update the weights.
4. Move on by $k_1$ and repeat.

**Important:** the hidden state is **not reset**. The forward memory goes through the whole sequence, and only the *gradient* is cut. This is better than cutting the text into independent pieces.

| Pros | Cons |
|---|---|
| much faster training | the gradient cannot teach dependencies longer than $k_2$ |
| less memory | |
| more stable gradients | |

---
## 5. LSTM

### 5.1 Paper: Long Short-Term Memory (1997, slides 48–59)

*Hochreiter & Schmidhuber, Neural Computation 1997. The forget gate was added by Gers et al., 2000*

**The problem.** The state of a vanilla RNN is completely rewritten at each step, going through a matrix and a tanh. Information is lost, and the gradient vanishes.

**The idea.** Add a second state, the **cell** $c_t$, which by default **stays the same**. Small networks called **gates** decide when to write, delete and read.

!fig[49 0.37 0.3 1 0.72] The LSTM has two states: h (the output) and c (the long-term memory).

A **gate** is a vector of numbers between 0 and 1, given by a sigmoid and multiplied element by element: 0 = closed, 1 = open. Each component of the memory has its own gate.

**Building the cell step by step**

!fig[53 0.03 0.4 0.99 0.95] The complete cell. Yellow: tanh. Red: gates. Blue-green: the cell.

| Step | Formula | Question it answers |
|---|---|---|
| **1. Candidate** | $g_t=\tanh W_g\binom{x_t}{h_{t-1}}$ | what could I write? (the same as a vanilla RNN) |
| **2. Input gate** | $i_t=\sigma\big(W_i\binom{x_t}{h_{t-1}}+b_i\big)$ | how much of it do I write? |
| **3. Forget gate** | $f_t=\sigma\big(W_f\binom{x_t}{h_{t-1}}+b_f\big)$ | how much of the old memory do I **keep**? |
| **4. Cell** | $\boxed{c_t=f_t\odot c_{t-1}+i_t\odot g_t}$ | old memory + new content |
| **5. Output gate** | $o_t=\sigma\big(W_o\binom{x_t}{h_{t-1}}+b_o\big)$ | how much do I show? |
| **6. State** | $h_t=o_t\odot\tanh c_t$ | the output |

*Careful with the name:* $f_t=1$ means **keep everything**, $f_t=0$ means forget.

**Why sigmoid for gates and tanh for the content?** A gate is a percentage, between 0 and 1. The content must be able to increase or decrease the memory, so it is between −1 and 1.

**Example.** Reading "The cat ... was", the network could write *subject: singular* in the cell when it sees *cat*, keep it with $f\approx1$ for the whole clause, and erase it when a new subject arrives. **Nobody writes these rules: the gates are learned.**

### 5.2 Why the gradient survives (slides 57–58)

!fig[57 0.04 0.32 0.96 0.9] The gradient flows along the cell (orange) through a sum and a product element by element.

Differentiate $c_t=f_t\odot c_{t-1}+i_t\odot g_t$ along the direct path:

$$\frac{\partial c_t}{\partial c_{t-1}}=\mathrm{diag}(f_t)\qquad\Longrightarrow\qquad\frac{\partial c_t}{\partial c_k}=\prod_{i=k+1}^t\mathrm{diag}(f_i)$$

Compare with the vanilla RNN:

| | Vanilla RNN | LSTM |
|---|---|---|
| Factor at each step | $\mathrm{diag}(1-h_t^2)\,W_h$ | $\mathrm{diag}(f_t)$ |
| Matrix product | yes, always the same | **no** |
| Non-linearity | yes | **no** |
| Can the network control it? | no | **yes**: $f_t\approx1$ keeps the gradient |
| Memory (slide 59) | about 10–20 steps | hundreds of steps |

It is the same principle as **ResNet**: an *additive* path that leaves the information intact.

**Two honest remarks.** The gradient can still vanish if $f_t<1$ for many steps, but then the network itself decided to forget. Other paths, through the gates, also exist, and the formula ignores them. A common trick is to start with a **large forget bias** ($b_f=1$), so that at the beginning the cell remembers.

```python
# [Written for these notes: the six formulas, against nn.LSTM]
torch.manual_seed(0)
d, n = 5, 8; lstm = nn.LSTM(d, n); x = torch.randn(10, 1, d)
Wx, Wh = lstm.weight_ih_l0, lstm.weight_hh_l0; b = lstm.bias_ih_l0 + lstm.bias_hh_l0
h, c, outs = torch.zeros(n), torch.zeros(n), []
for x_t in x[:, 0]:
    i, f, g, o = (Wx @ x_t + Wh @ h + b).chunk(4)            # PyTorch stacks the four blocks in this order
    i, f, o, g = i.sigmoid(), f.sigmoid(), o.sigmoid(), g.tanh()
    c = f * c + i * g                                        # forget + write
    h = o * c.tanh()                                         # read
    outs.append(h)
print("same as nn.LSTM:", torch.allclose(torch.stack(outs), lstm(x)[0][:, 0], atol=1e-6))
print({m.__name__: sum(p.numel() for p in m(d, n).parameters()) for m in [nn.RNN, nn.GRU, nn.LSTM]}, "<- 1 : 3 : 4")
```

**How much gradient arrives from step 60 to each earlier step?**

```python
# [Written for these notes]
def gradient_through_time(cell, T=60, n=64, forget_bias=None):
    torch.manual_seed(0); m = cell(8, n)
    if forget_bias is not None:                              # LSTM blocks: input, forget, cell, output
        with torch.no_grad(): m.bias_ih_l0[n:2 * n] = forget_bias; m.bias_hh_l0[n:2 * n] = 0
    x = torch.randn(T, 16, 8, requires_grad=True)
    m(x)[0][-1].sum().backward()
    return x.grad.norm(dim=(1, 2))

plt.figure(figsize=(7, 3.3))
for name, args in {"vanilla RNN": (nn.RNN,), "GRU": (nn.GRU,), "LSTM": (nn.LSTM,)}.items():
    plt.semilogy(range(60, 0, -1), gradient_through_time(*args), label=name)
plt.semilogy(range(60, 0, -1), gradient_through_time(nn.LSTM, forget_bias=3.0), label="LSTM, forget bias 3 (gate ≈ 0.95)")
plt.xlabel("how many steps back (1 = the last input)"); plt.ylabel("gradient norm"); plt.legend(fontsize=8)
plt.title("Gradient of the last state, before training"); plt.show()
```

With the default initialization **all three** decrease exponentially (straight lines in a logarithmic plot): an untrained gate is half open, $f\approx0.5$, and $0.5^{60}\approx10^{-18}$. With the forget gate near 1 (red) the gradient does not vanish. So the LSTM does not solve the problem by magic: it gives the network a **gate that can be opened**, and training (or the initial bias) opens it.

### 5.3 A task that needs memory

The first symbol decides the answer, then come 40 steps of noise. Only a network with a long memory can solve it.

```python
# [Written for these notes]
def batch(B=64, T=40):
    y = torch.randint(0, 4, (B,)); x = torch.zeros(T, B, 8)
    x[0, torch.arange(B), y] = 1                                                     # the symbol to remember
    noise = torch.randint(4, 8, (T - 1, B)); x[1:] = F.one_hot(noise, 8).float()     # distractors
    return x, y

class Classifier(nn.Module):
    def __init__(self, cell, n=32):
        super().__init__(); self.rnn, self.out = cell(8, n), nn.Linear(n, 4)
        if cell is not nn.RNN:                                                       # start with the "keep" gate open
            with torch.no_grad(): self.rnn.bias_ih_l0[n:2 * n] = 3.0                 # (forget gate in LSTM, update gate in GRU)
    def forward(self, x): return self.out(self.rnn(x)[0][-1])                        # many-to-one: last state

plt.figure(figsize=(7, 3.2))
for cell in [nn.RNN, nn.GRU, nn.LSTM]:
    torch.manual_seed(0); m = Classifier(cell); opt = torch.optim.Adam(m.parameters(), lr=3e-3); curve = []
    for step in range(800):
        x, y = batch(); out = m(x); loss = F.cross_entropy(out, y)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        curve.append((out.argmax(1) == y).float().mean().item())
    plt.plot(torch.tensor(curve).unfold(0, 25, 5).mean(1), label=f"{cell.__name__}: {sum(curve[-50:]) / 50:.0%} at the end")
plt.axhline(.25, ls=":", c="gray"); plt.xlabel("step / 5"); plt.ylabel("accuracy"); plt.legend(fontsize=8)
plt.title("Remember the first symbol for 40 steps (dotted: chance)"); plt.show()
```

*Honest remark:* this task is easy, and with a larger learning rate (0.01) the vanilla RNN learns it too. The advantage of the gates is that they make long memory **reliable**, not that a vanilla RNN can never have it.

> **Say it at the oral.** In a vanilla RNN the gradient is multiplied by the same matrix and by the derivative of tanh at every step, so it vanishes. In the LSTM, along the cell it is multiplied only by the forget gate, which is learned and can stay near 1.

---
## 6. GRU

### 6.1 Paper: GRU (2014, slides 61–67)

*Cho et al., [arXiv:1406.1078](https://arxiv.org/abs/1406.1078), the paper that introduced the RNN encoder–decoder for translation*

**The problem.** The LSTM works but is complicated: two states, three gates, four matrices.

**The idea.** Remove the separate cell and use **two gates**:

!fig[66 0.18 0.4 0.9 0.95] The complete GRU cell, with the equations of the update gate.

| Step | Formula | Meaning |
|---|---|---|
| **Reset gate** | $r_t=\sigma\big(W_r\binom{x_t}{h_{t-1}}+b_r\big)$ | how much of the past to use in the *candidate* |
| **Candidate** | $h'_t=\tanh W\binom{x_t}{r_t\odot h_{t-1}}$ | the proposed new state |
| **Update gate** | $z_t=\sigma\big(W_z\binom{x_t}{h_{t-1}}+b_z\big)$ | how much to renew the state |
| **State** | $\boxed{h_t=(1-z_t)\odot h_{t-1}+z_t\odot h'_t}$ | a weighted average of old and new |

**How to read it**

- $r_t=0$: the candidate ignores the past and starts again from the input.
- $z_t=0$: the state is **copied** unchanged. This is the long-term memory, and the gradient passes intact.
- One gate does the work of two. In the LSTM *keep* ($f$) and *write* ($i$) are independent; here they are $1-z$ and $z$, so writing more means forgetting more.

*A warning on notation:* in the original paper the roles of $z$ and $1-z$ are swapped. Slide 63 describes $z$ as "how much of the past is carried on", which is the convention of the paper, while the formula of slide 66 is the one above. At the oral, write the formula and say what $z=0$ means in it.

### 6.2 LSTM or GRU? (slide 67)

| | LSTM | GRU |
|---|---|---|
| Gates | 3 | 2 |
| States | $h_t$ and $c_t$ | $h_t$ |
| Parameters | 4 blocks | 3 blocks (25% fewer) |
| Speed | slower | faster |
| Long sequences | very strong | competitive |
| Short sequences | may be too much | often enough |

**Evidence.** [Chung et al. (2014)](https://arxiv.org/abs/1412.3555) found both clearly better than tanh on speech signals, with no overall winner. [Greff et al.](https://arxiv.org/abs/1503.04069) compared many LSTM variants: none is significantly better than the standard one, and the **forget gate** and the **output activation** are the most critical parts.

---
## 7. Deeper architectures (slides 69–70)

!fig[69 0.38 0.12 1 0.92] Stacked: the states of one layer are the inputs of the next.

**Multi-layer RNN.** A state $h_t^{(\ell)}$ depends on the previous step of the same layer and on the same step of the layer below. Higher layers learn more abstract features. Usually **2–4 layers**: the network is already deep in time.

!fig[70 0.38 0.12 1 0.92] Bidirectional: one RNN reads forwards, one backwards, and the output uses both.

**Bidirectional RNN.** To understand a word, the words *after* it are also useful: in "He said *Teddy* bears are on sale", we need *bears* to know that Teddy is not a person. Two RNNs with different weights read in the two directions, and their states are concatenated.

**Limit.** It needs the whole sequence, so it **cannot generate text** (the future does not exist yet) or work in real time.

---
## 8. Image captioning

### 8.1 Paper: Show and Tell (2015, slides 72–75)

*Vinyals, Toshev, Bengio & Erhan, [arXiv:1411.4555](https://arxiv.org/abs/1411.4555)*

**The problem.** Describe an image with a sentence. Earlier systems joined separate pieces (object detectors + sentence templates).

**The idea.** Translate "from image to English". In machine translation an RNN encoder reads the source sentence. Replace it with a **CNN**:

!fig[74 0.04 0.35 0.98 0.95] The CNN gives a vector. The LSTM starts from it and generates one word at a time.

**How it works**

1. A CNN trained on ImageNet turns the image into a vector, which is given to the LSTM **only once, at the beginning**. The authors tried giving it at every step: the results were worse, because the network uses the noise of the image and overfits more easily.
2. At each step the LSTM receives the previous word and gives a probability for each word of the vocabulary.
3. **Training:** maximize the probability of the correct sentence,
$$L(I,S)=-\sum_{t=1}^N\log p_t(S_t)$$
which is the sum of the cross-entropies of the correct word at each step. The inputs are the **true** previous words (*teacher forcing*).
4. **Inference:** feed back the generated word. **Beam search** keeps the $k$ best partial sentences instead of only one. They used $k=20$; with $k=1$ (*greedy*) they lost 2 BLEU points on average.

**The improvement.** BLEU on Pascal from 25 to **59** (people: 69). *BLEU* measures how many short word sequences the generated sentence shares with the reference sentences.

!fig[75 0.15 0.08 0.85 0.86] From correct captions (left) to captions unrelated to the image (right).

**Limit.** The whole image is compressed in **one vector**, and the decoder never looks at it again. Lecture 11 solves this with **attention**.

---
## 9. Exam practice

<details><summary><b>1. What is an RNN, and why does it share weights over time?</b></summary>

A network with a hidden state updated at every step: h_t = tanh(W_x x_t + W_h h_{t−1}). Sharing the weights allows any length, keeps the number of parameters constant, and lets what is learned at one position work at the others.
</details>

<details><summary><b>2. Explain backpropagation through time.</b></summary>

Unroll the network over the steps, compute each loss, and backpropagate through the unrolled graph. Because the weights are shared, the gradients of all the copies are summed and there is one update. The gradient is a double sum: over the losses t, and over all earlier states k ≤ t.
</details>

<details><summary><b>3. Derive the vanishing gradient.</b></summary>

∂h_t/∂h_k is the product, for i from k+1 to t, of diag(1 − h_i²)·W_h. The derivative of tanh is at most 1, so each factor has norm at most ‖W_h‖. If it is below 1, the product shrinks exponentially with t − k. The contributions from distant steps disappear, so long-term dependencies are not learned.
</details>

<details><summary><b>4. Why is it more severe than in a feedforward network?</b></summary>

Because the same matrix is multiplied at each step, so its effect accumulates always in the same direction. In a feedforward network the matrices are different. Also, there are as many "layers" as there are steps.
</details>

<details><summary><b>5. What is truncated BPTT?</b></summary>

Every k₁ steps we backpropagate only through the last k₂ steps and update. It is faster, needs less memory and is more stable, but the gradient cannot teach dependencies longer than k₂. The hidden state is not reset.
</details>

<details><summary><b>6. Write and explain the LSTM equations.</b></summary>

Candidate g = tanh(W_g[x, h]). Gates i, f, o = sigmoid of linear functions of [x, h]. Cell c_t = f ⊙ c_{t−1} + i ⊙ g: keep part of the old memory and add new content. State h_t = o ⊙ tanh(c_t). The gates are learned.
</details>

<details><summary><b>7. Why does the LSTM reduce the vanishing gradient?</b></summary>

Along the cell state there are only a sum and an element-wise product, so ∂c_t/∂c_{t−1} = diag(f_t). No matrix and no tanh. If the forget gate is near 1, the gradient passes almost unchanged. It is similar to a skip connection.
</details>

<details><summary><b>8. Compare LSTM and GRU.</b></summary>

The GRU has two gates (reset, update) and one state; the LSTM has three gates and two states. In the GRU keeping and writing are linked: h = (1 − z) ⊙ h_{t−1} + z ⊙ h′. It has fewer parameters and is faster, with similar performance.
</details>

<details><summary><b>9. When can't we use a bidirectional RNN?</b></summary>

When the future is not available: generating text, or real-time applications.
</details>

<details><summary><b>10. How does Show and Tell generate a caption?</b></summary>

A pre-trained CNN encodes the image in a vector, given to an LSTM at the start. The LSTM generates one word at a time, using the previous one as input, until the stop symbol. It is trained with the negative log-likelihood of the correct words, and beam search is used at inference. Its limit is the single vector for the whole image.
</details>

---
## Sources

**Books:** Goodfellow et al., [*Deep Learning*](https://www.deeplearningbook.org), ch. 10. Zhang et al., [*Dive into Deep Learning*, BPTT](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html).

**Papers opened while writing:** [GRU / RNN encoder–decoder](https://arxiv.org/abs/1406.1078), [Show and Tell](https://arxiv.org/abs/1411.4555), [Chung et al. 2014](https://arxiv.org/abs/1412.3555), [LSTM: a search space odyssey](https://arxiv.org/abs/1503.04069).

**Cited as on the slides, not opened:** Elman 1990; Werbos 1990; Williams & Peng 1990; Hochreiter & Schmidhuber 1997; Gers et al. 2000; Pascanu et al. 2013; Sutskever 2013; Jozefowicz et al. 2015.

**Code:** no course lab covers RNNs, so all the cells were written for these notes.
