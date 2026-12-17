<!-- slides: Lec11_Sequence_Modells.pdf -->
# Lecture 11: Sequence Models I – Attention

**The story of the lecture in five lines**

1. An encoder–decoder compresses the whole input into **one vector**, and the decoder must use it for every word.
2. That vector is a **bottleneck**: long sentences and detailed images do not fit.
3. **Attention** removes it. At each step the decoder looks at **all** the encoder states and takes a weighted average of them.
4. The weights are learned from the task alone, and they can be read: they show *where the model looks*.
5. The idea was born for translation (Bahdanau, 2015), then used for images (Show, Attend and Tell) and, at large scale, in Google Translate (GNMT). Lecture 12 removes the RNN and keeps only attention.

| Symbol | Meaning |
|---|---|
| $h_j$ | encoder state (or $a_i$: feature vector of an image region) |
| $s_t$ | decoder state |
| $u_{t,j}$ | score: how well output $t$ and input $j$ match |
| $\alpha_{t,j}$ | attention weight; they sum to 1 over $j$ |
| $z_t$ | context vector at step $t$ |
| $v$ | the fixed vector of models without attention |

**The one formula of this lecture.** Every attention model here follows the same three steps:

$$\boxed{u_{t,j}=\mathrm{score}(\text{decoder state},h_j)\quad\to\quad\alpha_{t,j}=\frac{\exp(u_{t,j})}{\sum_k\exp(u_{t,k})}\quad\to\quad z_t=\sum_j\alpha_{t,j}\,h_j}$$

*Score, softmax, weighted average.*

---
## 1. Image captioning: training, decoding, evaluating

### 1.1 Teacher forcing and its price (slides 4–8)

!fig[7 0.04 0.3 1 0.95] Training: the input of each step is the **correct** previous word.

**Teacher forcing:** in training the decoder receives the true previous word, even if it would have predicted another. One early mistake does not spoil the rest of the sentence, and learning is faster.

!fig[8 0.04 0.3 1 0.8] Test: the input of each step is the **prediction** of the model.

**The price.** At test time there is no truth to feed. A wrong word becomes the next input, and the model is in a situation it never saw in training, so errors can accumulate. This difference is called *exposure bias*.

### 1.2 Which sentence should we choose? (slides 9–11)

We want the most probable **whole** caption:

$$\arg\max_{y_1,\dots,y_T}\prod_{t=1}^Tp(y_t\mid y_{<t},I)$$

With 10,000 words and 10 positions there are $10^{40}$ candidates, so we need a strategy:

| Strategy | How | Pro and con |
|---|---|---|
| **Greedy** | always take the most likely word | fast, but a good word now can lead to a bad sentence |
| **Sampling** | draw a word from the distribution | varied, but not the most likely |
| **Beam search** | keep the $k$ best partial sentences | a compromise; costs $k$ times more |

!fig[11 0.4 0.3 1 0.87] Beam search with k = 2. Orange: kept. Dashed: discarded.

**Beam search, step by step**

1. Start with START.
2. Extend each of the $k$ partial sentences with **every** word of the vocabulary.
3. Score them with the sum of the log-probabilities, $S(y_{1:t})=\sum_{\tau=1}^t\log p(y_\tau\mid y_{<\tau},I)$, and keep the best $k$.
4. Repeat until STOP.

**Why logarithms?** The product of many small probabilities becomes too small for the computer, and the log turns it into a sum. With $k=1$ we get greedy decoding. Beam search is still **approximate**: it may miss the best sentence.

```python
# [Written for these notes: a small example where greedy is wrong]
import torch, torch.nn as nn, torch.nn.functional as F
import math, matplotlib.pyplot as plt
from collections import Counter

P = {"START": {"The": .5, "A": .4, "One": .1}, "The": {"dog": .4, "cat": .3, "bed": .3}, "A": {"dog": .9, "cat": .1}, "One": {"cat": 1.}}
def beam(k, T=2):
    beams = [(["START"], 0.0)]
    for _ in range(T):
        new = [(s + [w], lp + math.log(p)) for s, lp in beams for w, p in P[s[-1]].items()]   # extend everything
        beams = sorted(new, key=lambda b: -b[1])[:k]                                          # keep the best k
    return beams[0]
for k in [1, 2]:
    s, lp = beam(k); print(f"k = {k}: {' '.join(s[1:])}  probability {math.exp(lp):.2f}")
```

Greedy takes *The* (0.5 > 0.4) and ends with $0.5\cdot0.4=0.20$. Beam search also keeps *A*, and finds $0.4\cdot0.9=0.36$.

---
### 1.3 BLEU: how good is a caption? (slides 12–20)

*Papineni et al., ACL 2002*

Many different sentences can be correct. So we compare the candidate with **several human references** and count the **n-grams** (sequences of $n$ words) they share.

!fig[15 0.04 0.4 1 0.95] The fraction of the candidate's n-grams found in the reference.

**Problem 1: repetitions.** The candidate "the the the the the the the" has every word in the reference, so precision 7/7. **Solution: clipping.** An n-gram counts at most as many times as it appears in one reference:

$$\mathrm{Count_{clip}}(g)=\min\Big(\mathrm{Count}(g),\ \max_{\text{ref}}\mathrm{Count_{ref}}(g)\Big),\qquad p_n=\frac{\sum_g\mathrm{Count_{clip}}(g)}{\sum_g\mathrm{Count}(g)}$$

In the example $p_1=2/7$.

**Problem 2: short sentences.** The candidate "the cat" has perfect precision. **Solution: the brevity penalty**, with candidate length $c$ and reference length $r$:

$$\mathrm{BP}=\begin{cases}1&c>r\\ e^{1-r/c}&c\le r\end{cases}$$

For $c=2$, $r=6$ we get $e^{1-3}=e^{-2}\approx0.14$.

**Putting it together:**

$$\mathrm{BLEU}=\mathrm{BP}\cdot(p_1p_2p_3p_4)^{1/4}$$

It is a **geometric** mean, so one $p_n=0$ makes the whole score 0. This is why BLEU is computed on the **whole corpus** and not on one sentence.

| Pros | Cons |
|---|---|
| cheap, works for any language | exact matches only: *sofa* ≠ *couch* |
| agrees with people on large corpora | unreliable on single sentences |

On COCO (5 captions per image) it is reported with METEOR, ROUGE-L and CIDEr.

```python
# [Written for these notes: BLEU from the formulas, on the examples of slides 15-18]
def ngrams(s, n): w = s.lower().split(); return Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
def p_n(cand, refs, n):
    c = ngrams(cand, n); return sum(min(k, max(ngrams(r, n)[g] for r in refs)) for g, k in c.items()), sum(c.values())
def bleu(cand, refs, N=4):
    c = len(cand.split()); r = min((len(x.split()) for x in refs), key=lambda l: (abs(l - c), l))
    ps = [a / b if b else 0 for a, b in (p_n(cand, refs, n) for n in range(1, N + 1))]
    return (1 if c > r else math.exp(1 - r / c)) * math.prod(ps) ** (1 / N)
ref = ["the cat is on the mat"]
print("precisions of 'the cat sat on the mat':", ["%d/%d" % p_n("the cat sat on the mat", ref, n) for n in range(1, 5)], " BLEU-4 =", bleu("the cat sat on the mat", ref))
print("'the' x 7, clipped: %d/%d" % p_n("the " * 7, ref + ["there is a cat on the mat"], 1))
print(f"BLEU-2 of 'the cat': {bleu('the cat', ref, 2):.2f} (only the brevity penalty)")
```

---
## 2. Visual attention

### 2.1 Paper: Show, Attend and Tell (2015, slides 22–34)

*Xu et al., ICML 2015, [arXiv:1502.03044](https://arxiv.org/abs/1502.03044)*

**The problem.** In Show and Tell the image is one vector, seen once. When the decoder writes "frisbee", it cannot go back and look at the frisbee.

**The idea.** For each word, look at a **different region**.

!fig[25 0.18 0.33 0.85 0.78] The CNN gives a grid of features. The LSTM attends to it while writing.

**Step 1: keep the grid.** Take the features from a **convolutional** layer, not from a fully connected one, because the positions are still there. The map $14\times14\times512$ is read as $L=196$ vectors $a_i\in\mathbb R^{512}$, one for each region.

**Step 2: attention at each step.**

!fig[28 0.04 0.3 0.8 0.85] Inside the attention block.

$$u_{t,i}=f_{att}(a_i,h_{t-1}),\qquad\alpha_{t,i}=\frac{\exp(u_{t,i})}{\sum_{k=1}^L\exp(u_{t,k})},\qquad z_t=\sum_{i=1}^L\alpha_{t,i}\,a_i$$

- $f_{att}$ is a small MLP trained with the rest. It asks: *given what I have written so far ($h_{t-1}$), how useful is region $i$?*
- The softmax turns the scores into weights that sum to 1.
- $z_t$ has the size of one $a_i$, whatever $L$ is.

**Step 3: write a word.** The LSTM receives the previous word and $z_t$. The first state $h_0$ comes from the **mean** of all the $a_i$:

!fig[27 0.02 0.3 0.95 0.82] The decoder unrolled. Each step has its own attention and its own context.

### 2.2 Soft and hard attention (slides 29–31)

| | Soft | Hard |
|---|---|---|
| $z_t$ | weighted **average** of all regions | **one** region, drawn with probabilities $\alpha_t$ |
| Differentiable | **yes** | no: sampling blocks the gradient |
| Training | backpropagation | a variational bound / REINFORCE |
| Attention maps | spread out | one sharp point |

**Soft is the default**, because it trains with normal backpropagation.

!fig[31 0.02 0.38 1 0.75] Soft attention (top) and hard attention (bottom), word by word.

**The improvement.** BLEU improves over Show and Tell on almost all datasets and measures (slide 32). Hard is slightly better than soft on most BLEU scores. Just as important, we can **see** why the model wrote a word:

!fig[33 0.06 0.17 0.95 0.85] The bright region follows the underlined word.

When the caption is wrong, the map often explains the mistake (slide 34): a violin taken for a *skateboard*, for example.

> **Say it at the oral.** Nobody tells the network where to look. The captioning loss alone teaches it, because looking at the right region makes the right word more probable.

---
## 3. Attention in vision (slides 36–38)

**Residual attention network** (Wang et al., 2017): inside a CNN, a *mask branch* $M(x)\in(0,1)$ weighs the features of the main *trunk* $T(x)$:

$$H(x)=(1+M(x))\odot T(x)$$

**Why the 1+?** With $M\odot T$ alone, multiplying many times by numbers below 1 would make the features smaller and smaller. With $1+M$, a mask equal to 0 leaves the features unchanged. It is the idea of ResNet again.

!fig[36 0.4 0.22 1 0.75] Different modules attend to different parts: low layers remove the background, high layers find the object.

**Monocular depth estimation** (D. Xu et al., 2018): estimate depth from a single image. Attention maps decide which information passes between features at different scales, inside a CRF (a model that makes neighbouring predictions consistent). The result has sharper edges:

!fig[38 0.04 0.32 1 0.8] From the image (a), the result with attention (d) is closer to the truth (b) than the previous model (c).

---
## 4. Translation: sequence to sequence

### 4.1 Paper: Seq2seq (2014, slides 42–46)

*Sutskever, Vinyals & Le, [arXiv:1409.3215](https://arxiv.org/abs/1409.3215)*

**The problem.** In translation, the input and the output have **different lengths** and a different word order. An RNN with one output for each input does not work. The systems of the time (*statistical machine translation*, SMT) were made of many separate parts.

**The idea.** Two LSTMs: the first reads, the second writes.

!fig[43 0.04 0.32 0.95 0.82] Encoder (orange) and decoder (blue). They communicate only through v.

$$h_j=f(x_j,h_{j-1}),\qquad v=h_{T_x},\qquad p(y_t\mid y_{<t},x)=p(y_t\mid y_{<t},v)$$

The last equality is an **assumption of the model**: $v$ contains everything about the sentence $x$. The decoder stops when it produces `<EOS>` (*end of sentence*).

**Three choices that mattered**

1. Two different LSTMs, **4 layers** each: deep was much better than shallow.
2. **Reverse the source sentence** (*c b a* instead of *a b c*). The first source word is now close to the first target word, and these short dependencies make the optimization easier.
3. Beam search. A beam of 2 already gives most of the benefit.

**The improvement.** 34.8 BLEU on English→French with an ensemble of 5 LSTMs, against 33.3 of the statistical system. It was the first time that a neural network trained end to end beat it on a large task.

**The limit: the bottleneck.** A sentence of 5 words and one of 50 are compressed in the same fixed-size vector.

### 4.2 Paper: RNN encoder–decoder (2014, slides 47–49)

*Cho et al., [arXiv:1406.1078](https://arxiv.org/abs/1406.1078).* The same year, the same idea, with the GRU (Lecture 10). The context is given to **every** decoder step, not only to the first:

$$s_t=f(s_{t-1},y_{t-1},v),\qquad p(y_t\mid y_{<t},x)=g(s_t,y_{t-1},v)$$

So $v$ is not forgotten along the way. But it is still **one vector of fixed size**, and the quality falls for long sentences:

!fig[49 0.46 0.3 0.97 0.82] Without attention (RNNenc) BLEU collapses with length. With attention (RNNsearch-50) it does not.

---
## 5. Attention as alignment

### 5.1 Paper: Bahdanau attention (2015, slides 51–58)

*Bahdanau, Cho & Bengio, ICLR 2015, [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)*

**The problem.** The authors suspect that the fixed-length vector is the bottleneck.

**The idea.** Don't compress. Keep **all the encoder states**, and let the decoder search among them at each step. The context becomes $z_t$, **different for each word**.

!fig[54 0.4 0.32 1 0.92] One decoding step: compare the previous state with each word, then average.

**How it works**

1. **Bidirectional encoder:** $h_j=[\overrightarrow h_j;\overleftarrow h_j]$. Each state describes word $j$ together with what comes before and after.
2. **Score** (*alignment model*): $u_{t,j}=a(s_{t-1},h_j)$, a small MLP. In the paper, $a(s,h)=\mathbf v^\top\tanh(W_as+U_ah)$. It is called **additive** attention.
3. **Weights:** $\alpha_{t,j}=\mathrm{softmax}_j(u_{t,j})$
4. **Context:** $z_t=\sum_j\alpha_{t,j}h_j$
5. **New state:** $s_t=f(s_{t-1},y_{t-1},z_t)$

**Why use $s_{t-1}$ and not $s_t$?** Because $s_t$ is computed from $z_t$, so it does not exist yet.

**Why it works.** The decoder no longer needs to remember the whole sentence. The gradient also has a **short path** from each output word to each input word, with no long chain of RNN steps.

**The weights are an alignment.** They tell which source words each translated word comes from. No alignment labels were given:

!fig[56 0.43 0.15 0.88 0.85] Each row is a French word. Mostly diagonal, but "zone économique européenne" reverses the order of "European Economic Area".

**The improvement.** BLEU stays high even for long sentences (slide 58): RNNsearch-50 does not get worse at 50 words and more.

**Cost.** For each output word we score all the input words: $T_x\times T_y$ scores.

> **Say it at the oral.** Without attention, $p(y_t\mid\dots)$ depends on one fixed $v$. With attention it depends on $z_t=\sum_j\alpha_{t,j}h_j$, a new one for every word. The weights are a soft alignment learned together with the translation.

```python
# [Written for these notes: encoder-decoder with and without Bahdanau attention, on "reverse the sequence"]
V, BOS = 11, 10                                                     # 10 symbols + the start symbol
class Seq2Seq(nn.Module):
    def __init__(self, attention, n=48):
        super().__init__(); self.attention = attention
        self.emb = nn.Embedding(V, n); self.enc = nn.GRU(n, n, bidirectional=True)
        self.init = nn.Linear(2 * n, n); self.dec = nn.GRUCell(n + 2 * n, n); self.out = nn.Linear(n, V - 1)
        self.Wa, self.Ua, self.va = nn.Linear(n, n, bias=False), nn.Linear(2 * n, n, bias=False), nn.Linear(n, 1, bias=False)

    def forward(self, x, y=None):                                   # x: (T, B). With y: teacher forcing
        h, last = self.enc(self.emb(x)); v = torch.cat([last[0], last[1]], -1)      # v: the single fixed vector
        s, prev, logits, alphas = torch.tanh(self.init(v)), torch.full((x.shape[1],), BOS), [], []
        for t in range(len(x)):
            if self.attention:
                u = self.va(torch.tanh(self.Wa(s)[None] + self.Ua(h)))              # 1. scores (T, B, 1), from s_{t-1}
                alpha = u.softmax(0)                                                # 2. weights
                z = (alpha * h).sum(0)                                              # 3. context
                alphas.append(alpha[..., 0])
            else: z = v                                                             # the same context at every step
            s = self.dec(torch.cat([self.emb(prev), z], -1), s); logits.append(self.out(s))
            prev = y[t] if y is not None else logits[-1].argmax(-1)                 # truth in training, prediction in test
        return torch.stack(logits), (torch.stack(alphas) if alphas else None)

models = {}
for att in [False, True]:
    torch.manual_seed(0); m = Seq2Seq(att); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for step in range(1200):
        T = torch.randint(3, 16, (1,)).item(); x = torch.randint(0, 10, (T, 64)); y = x.flip(0)
        loss = F.cross_entropy(m(x, y)[0].reshape(-1, 10), y.reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    models[att] = m.eval()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); lengths = range(3, 26, 2)
with torch.no_grad():
    for att, m in models.items():
        acc = [(m(x)[0].argmax(-1) == x.flip(0)).float().mean().item() for x in (torch.randint(0, 10, (T, 300)) for T in lengths)]
        ax[0].plot(lengths, acc, "o-", label="with attention" if att else "one fixed vector")
    x = torch.randint(0, 10, (10, 1)); _, A = models[True](x)
ax[0].axvline(15, ls=":", c="gray"); ax[0].set_xlabel("sequence length (dotted: longest in training)"); ax[0].set_ylabel("correct symbols"); ax[0].legend()
ax[1].imshow(A[:, :, 0], cmap="gray"); ax[1].set_xticks(range(10), x[:, 0].tolist()); ax[1].set_yticks(range(10), x[:, 0].flip(0).tolist())
ax[1].set_xlabel("input"); ax[1].set_ylabel("output"); ax[1].set_title("learned attention weights"); plt.tight_layout(); plt.show()
```

This small experiment has the same two results as the paper. The fixed vector fails as the length grows, and the attention weights show the alignment, here a reversed diagonal.

---
### 5.2 Paper: Luong attention (2015, slides 59–62)

*Luong, Pham & Manning, EMNLP 2015, [arXiv:1508.04025](https://arxiv.org/abs/1508.04025)*

**The questions.** Can the score be simpler? Do we really need to look at all the words?

**1. Simpler scores**

| Name | $\mathrm{score}(s_t,h_j)$ | Note |
|---|---|---|
| **dot** | $s_t^\top h_j$ | no parameters; needs equal sizes |
| **general** | $s_t^\top W_ah_j$ | one matrix |
| **concat** | $\mathbf v_a^\top\tanh(W_a[s_t;h_j])$ | similar to Bahdanau |

The **dot product** is very fast, because it is a single matrix multiplication. Transformers will use it (Lecture 12).

**2. Global and local attention**

!fig[60 0.04 0.3 0.95 0.88] Global: all the words. Local: a small window around an estimated position.

**Local attention** first predicts *where* to look, then attends only there:

$$\mu_t=T_x\cdot\sigma\big(w_p^\top\tanh(W_ps_t)\big),\qquad\alpha_{t,j}=\mathrm{softmax}_j(u_{t,j})\,\exp\Big(-\frac{(j-\mu_t)^2}{2\sigma^2}\Big)$$

- The sigmoid gives a number between 0 and 1. Multiplied by the length $T_x$, it is a **position** in the sentence.
- The Gaussian favours the words near $\mu_t$. The window is $[\mu_t-D,\mu_t+D]$ and $\sigma=D/2$.
- It is a compromise: cheap like *hard* attention, but **differentiable** like *soft* attention.

**3. Another order of operations.** Bahdanau uses $s_{t-1}$ to compute $z_t$, then $s_t$. Luong computes $s_t$ first, uses it for the scores, then combines: $\tilde s_t=\tanh(W_c[z_t;s_t])$, from which $y_t$ is predicted.

**The improvement.** On English→German: 13.9 BLEU without attention, **20.9** with local attention, **23.0** with an ensemble of 8 models, above the winner of WMT'14 (20.7). *(The step from 13.9 to 20.9 also includes other additions: reversed source, dropout, input feeding and replacement of unknown words.)*

!fig[62 0.46 0.35 1 0.85] Quality and sentence length: only the model without attention (red) falls.

---
## 6. Translation at scale

### 6.1 Paper: GNMT (2016, slides 63–70)

*Wu et al., [arXiv:1609.08144](https://arxiv.org/abs/1609.08144)*

**The problem.** Neural translation was good in the laboratory, but slow, weak on rare words, and sometimes it forgot to translate part of the sentence.

!fig[66 0.13 0.16 0.9 0.88] 8 encoder and 8 decoder layers, connected by attention and spread over several GPUs.

| Problem | Solution |
|---|---|
| Deep LSTMs are hard to train | **residual connections** between layers |
| Training is slow | layers on different GPUs, working as a pipeline |
| Rare words | **wordpieces**: split words into frequent pieces |
| Slow translation | low-precision arithmetic, TPUs |
| Beam search prefers short sentences | **length normalization** |
| Missing parts | **coverage penalty**: reward translations whose attention covers all the source words |

**Two design choices explained**

- **Only the bottom encoder layer is bidirectional** (slide 67). A bidirectional layer must finish the whole sentence, in both directions, before the next one can start. Unidirectional layers work in a *pipeline*: layer 3 starts while layer 2 is still reading.
- **Attention uses the bottom decoder layer** (slide 69), $u_{t,j}=a(s^{(1)}_{t-1},h_j)$. If it used the top one, every step would have to wait for all 8 layers of the previous step. The context is then sent to **all** the decoder layers.

!fig[69 0.49 0.3 1 0.92] The context is computed with layer 1 and sent to all layers.

**Why does beam search prefer short sentences?** Every word adds a negative log-probability, so longer sentences always have a lower score. Dividing by a function of the length corrects this.

**The improvement.** About **60% fewer translation errors** than the previous phrase-based system, according to people who compared the two. On a scale from 0 to 6, it closes 58–87% of the gap with human translators (slide 70).

**The remaining limit.** An RNN computes one step after another, so it cannot be parallelized over time. The next question is: **if attention already connects all the words, do we still need the RNN?** (Lecture 12)

---
## 7. Exam practice

<details><summary><b>1. What is the bottleneck of seq2seq, and how does attention solve it?</b></summary>

The whole input is compressed in one fixed-size vector, so long sentences lose information. With attention the decoder keeps all the encoder states, and at each step computes a new context, a weighted average of them.
</details>

<details><summary><b>2. Write the attention equations.</b></summary>

Score u_{t,j} = a(s_{t−1}, h_j). Weights α_{t,j} = softmax over j of u_{t,j}. Context z_t = Σ_j α_{t,j} h_j. New state s_t = f(s_{t−1}, y_{t−1}, z_t).
</details>

<details><summary><b>3. Compare Bahdanau and Luong.</b></summary>

Bahdanau: additive score (MLP), previous state s_{t−1}, bidirectional encoder, all words. Luong: simpler scores (dot, general, concat), current state s_t, and local attention, which looks at a window around a predicted position.
</details>

<details><summary><b>4. Soft or hard attention?</b></summary>

Soft takes a weighted average, is differentiable and trains with backpropagation. Hard samples one region, is not differentiable and needs REINFORCE. Local attention is a compromise.
</details>

<details><summary><b>5. How does Show, Attend and Tell work?</b></summary>

A CNN gives a 14×14 grid of 512-dimensional vectors. At each word, an MLP scores every region given the LSTM state. A softmax gives the weights, and the weighted average of the regions goes to the LSTM, which predicts the word. The maps show where the model looks.
</details>

<details><summary><b>6. What is teacher forcing? What is its disadvantage?</b></summary>

In training the decoder gets the correct previous word. At test time it gets its own prediction, so it may meet situations it has never seen and errors accumulate.
</details>

<details><summary><b>7. Explain beam search.</b></summary>

Keep the k partial sentences with the highest sum of log-probabilities, extend each with every word, keep the best k, and repeat. k = 1 is greedy. It is approximate and costs k times more. It prefers short sentences, hence length normalization.
</details>

<details><summary><b>8. How is BLEU computed?</b></summary>

Geometric mean of the clipped n-gram precisions for n = 1 to 4, times a brevity penalty exp(1 − r/c) when the candidate is shorter than the reference. Clipping prevents rewards for repeated words. It is computed on the whole corpus.
</details>

<details><summary><b>9. Why does Sutskever reverse the source sentence?</b></summary>

The first source words come close to the first target words. The shorter dependencies make optimization easier.
</details>

<details><summary><b>10. What are the main ideas of GNMT?</b></summary>

8 + 8 LSTM layers with residual connections, attention from the bottom decoder layer to the top encoder layer, only one bidirectional layer (for parallelism), wordpieces for rare words, and beam search with length normalization and coverage penalty. About 60% fewer errors than the phrase-based system.
</details>

---
## Sources

**Papers opened while writing:** [Show and Tell](https://arxiv.org/abs/1411.4555), [Show, Attend and Tell](https://arxiv.org/abs/1502.03044), [Seq2seq](https://arxiv.org/abs/1409.3215), [RNN encoder–decoder](https://arxiv.org/abs/1406.1078), [Bahdanau](https://arxiv.org/abs/1409.0473), [Luong](https://arxiv.org/abs/1508.04025), [GNMT](https://arxiv.org/abs/1609.08144).

**Cited as on the slides, not opened:** [BLEU](https://aclanthology.org/P02-1040/) (Papineni et al. 2002), [Residual attention network](https://arxiv.org/abs/1704.06904), [Structured attention for depth](https://arxiv.org/abs/1803.11029).

**Further reading:** Zhang et al., [*Dive into Deep Learning*](https://d2l.ai), chapters on modern RNNs and on attention.

**Code:** no course lab covers this lecture, so all the cells were written for these notes.
