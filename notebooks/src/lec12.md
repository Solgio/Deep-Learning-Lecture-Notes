<!-- slides: Lec12_Sequence_Models.pdf -->
# Lecture 12: Sequence Models II – Beyond Recurrence

**The story of the lecture in five lines**

1. RNNs are slow because step $t$ must wait for step $t-1$. Can we process all the positions at once?
2. **Convolutions** can (TCN, ConvS2S), but they see far only with many layers.
3. The **Transformer** uses **attention only**: every word looks at every other word, in one layer and in parallel.
4. Transformers need a lot of data, so they are **pre-trained** on raw text (BERT, GPT) and then adapted.
5. The same model works on images cut into **patches** (ViT). DeiT makes it work with less data, Swin makes it cheaper and hierarchical.

| Symbol | Meaning |
|---|---|
| $n$ | length of the sequence |
| $d$ | size of the token vectors (512 in the paper) |
| $Q,K,V$ | matrices of queries, keys, values |
| $d_k$ | size of queries and keys (64 in the paper) |
| $h$ | number of heads (8 in the paper) |
| $k,\ d_l$ | filter size and dilation of layer $l$ (for convolutions) |

---
## 1. Why leave RNNs? (slides 4–8)

| Problem | Why |
|---|---|
| **Sequential** | $h_t$ needs $h_{t-1}$: $n$ steps one after another. GPUs are good at parallel work, so they are wasted |
| **Long paths** | information from $x_1$ crosses $n$ steps before reaching $h_n$: the gradient vanishes |
| **Memory** | BPTT must keep all the hidden states |

Attention (Lecture 11) shortened the paths between encoder and decoder, but the encoder and the decoder were still RNNs.

!fig[8 0.04 0.32 0.5 0.97] An RNN reads left to right. A convolutional network works on all positions at once, layer by layer.

---
## 2. Convolutions for sequences

### 2.1 Dilated convolutions (slides 9–10)

**The problem.** With small filters, the receptive field grows slowly. Large filters have many weights.

**The idea:** keep the filter small, but **leave gaps** between its inputs.

$$F(t)=\sum_{i=0}^{k-1}f(i)\,x_{t-d\cdot i}$$

With dilation $d$ we take one input every $d$. With $d=1$ it is a normal convolution. The filter has only $k$ weights but covers $(k-1)d+1$ inputs:

!fig[10 0.42 0.3 0.96 0.95] Three weights in each case. With dilation 4 they cover 9 inputs.

### 2.2 Paper: TCN (2018, slides 11–16)

*Bai, Kolter & Koltun, [arXiv:1803.01271](https://arxiv.org/abs/1803.01271)*

**The question.** Are RNNs really the best choice for sequences, or is it a habit?

**The idea.** A simple convolutional network with three ingredients:

1. **Causal convolutions.** The output at $t$ uses only inputs **up to $t$**, never the future. In practice: add $(k-1)d$ zeros **on the left only**. The output has the same length as the input.
2. **Dilation that doubles** at each layer, $d_l=2^{l-1}$:

!fig[13 0.44 0.45 1 0.88] With k = 2 and dilations 1, 2, 4, the output sees 8 inputs with only 3 layers.

$$r=1+(k-1)\sum_{l=1}^Ld_l$$

Each layer adds $(k-1)d_l$ inputs to the receptive field. Since $1+2+4+\dots+2^{L-1}=2^L-1$, the field grows **exponentially** with depth. Without dilation it would grow linearly.

3. **Residual blocks:** two dilated causal convolutions with weight normalization, ReLU and dropout, plus a skip connection (with a 1×1 convolution if the number of channels changes).

**The improvement.** Better than LSTM and GRU on most of the benchmarks: for example 99.0% on sequential MNIST, against 96.2% (GRU) and 87.2% (LSTM).

| Advantages | Limits |
|---|---|
| parallel | sees only the last $r$ inputs; an RNN can in theory remember everything |
| receptive field easy to control | in testing it must keep the last $r$ inputs, not just one state |
| stable gradients | LSTM better on word-level PTB (perplexity 78.9 vs 88.7; lower is better) |

```python
# [Written for these notes: a causal dilated convolution, and a test that it never looks at the future]
import torch, torch.nn as nn, torch.nn.functional as F
import math, numpy as np, matplotlib.pyplot as plt
torch.manual_seed(0)

class CausalConv(nn.Module):
    def __init__(self, c_in, c_out, k, d):
        super().__init__(); self.pad, self.conv = (k - 1) * d, nn.Conv1d(c_in, c_out, k, dilation=d)
    def forward(self, x): return self.conv(F.pad(x, (self.pad, 0)))          # zeros on the left only

tcn = nn.Sequential(*[CausalConv(1, 1, k=2, d=2 ** l) for l in range(3)])
x = torch.randn(1, 1, 20, requires_grad=True); tcn(x)[0, 0, 12].backward()
print("output 12 depends on the inputs:", x.grad[0, 0].nonzero().flatten().tolist(), "-> receptive field 8")
```

---
### 2.3 Paper: ConvS2S (2017, slides 17–28)

*Gehring et al., [arXiv:1705.03122](https://arxiv.org/abs/1705.03122)*

**The problem.** Translation with LSTMs (GNMT) is accurate but slow.

**The idea.** Replace **both** LSTMs, encoder and decoder, with convolutions. Keep attention.

!fig[23 0.48 0.05 1 1] ConvS2S. Top: encoder. Centre: attention. Bottom left: decoder, whose triangles see only previous words.

**The four ingredients**

1. **Position embeddings.** A convolution knows the local order, but not *where* in the sentence it is. So add to each word a learned vector for its position: $e_i=w_i+p_i$. *(Removing them costs only about 0.5 BLEU, because convolutions already carry some order.)*
2. **Gated Linear Units (GLU):** $v([A\ B])=A\otimes\sigma(B)$. The convolution gives twice the channels: half are the content $A$, half control the gates $\sigma(B)$. It is the idea of the LSTM gates, without recurrence. The path through $A$ is linear, so gradients flow well.
3. **Causal decoder.** The triangle is moved to the left, so that future words are not used. With 6 blocks and $k=5$, each output sees $6\cdot4+1=25$ inputs.
4. **Multi-step attention.** **Each** decoder layer has its own attention, a dot product with the encoder outputs:

$$a^l_{ij}=\frac{\exp(d^l_i\cdot z^u_j)}{\sum_t\exp(d_i^l\cdot z^u_t)},\qquad c_i^l=\sum_ja^l_{ij}(z^u_j+e_j)$$

The sum contains both the encoder output $z_j$ (the word **in context**) and the embedding $e_j$ (the word **itself**). With several layers, the network can look more than once, and each time it knows where it looked before.

**The improvement.** Better than GNMT: 25.16 vs 24.61 BLEU (En–De) and 40.51 vs 38.95 (En–Fr), and **9.3 times faster** in generation. Many layers with small filters ($k=3$) work better than few with wide filters.

**The remaining limit.** Two distant words are connected only after many layers.

---
## 3. The Transformer

### Paper: Attention is all you need (2017, slides 29–58)

*Vaswani et al., [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)*

**The idea.** Remove recurrence **and** convolution. Use attention to connect the words of the **same** sentence (*self-attention*), and fully connected layers for the rest.

| Layer | Operations per layer | Sequential steps | Path between two distant words |
|---|---|---|---|
| RNN | $O(n\,d^2)$ | $O(n)$ | $O(n)$ |
| Convolution | $O(k\,n\,d^2)$ | $O(1)$ | $O(n/k)$, or $O(\log_kn)$ if dilated |
| **Self-attention** | $O(n^2d)$ | $\mathbf{O(1)}$ | $\mathbf{O(1)}$ |

*(Table 1 of the paper.)* Every pair of words is connected in **one step**. The price is $n^2$.

### 3.1 The general structure (slides 32–35)

!fig[33 0.37 0.18 1 0.85] Six encoder layers and six decoder layers. The output of the last encoder goes to every decoder.

- **Encoder:** reads the whole sentence and gives one vector per word, *in context*.
- **Decoder:** writes one word at a time, using the encoder output and the words already written.

!fig[34 0.4 0.38 1 0.75] The sub-layers. The decoder has one more: attention to the encoder.

### 3.2 Tokens and embeddings (slides 36–37)

!fig[36 0.04 0.3 1 0.85] Text → tokens → numbers → vectors.

| Tokens | Problem |
|---|---|
| Words | rare words are unknown: `[UNK]` |
| Characters | very long sequences |
| **Sub-words** (BPE, WordPiece) | the compromise: frequent words stay whole, rare ones are split (*un-believ-able*). About 30–50 thousand tokens |

Each token ID selects a row of a learned matrix $E\in\mathbb R^{\lvert V\rvert\times d}$.

### 3.3 Positional encoding (slides 39–40)

**The problem.** Self-attention is a weighted sum, and a sum does not depend on the order. *"The dog bites the man"* and *"The man bites the dog"* would give the same vectors.

**The solution.** Add to each embedding a vector that depends on its position:

$$PE_{(pos,2i)}=\sin\Big(\frac{pos}{10000^{2i/d}}\Big),\qquad PE_{(pos,2i+1)}=\cos\Big(\frac{pos}{10000^{2i/d}}\Big)$$

**How to read it.** Each pair of dimensions $(2i,2i+1)$ is the hand of a **clock**. For small $i$ it turns fast, for large $i$ slowly. Like hours, minutes and seconds, the set of all the hands identifies the position.

**Why sine and cosine together?** Moving by $k$ positions is a **rotation**, the same for every $pos$. Write $\omega=1/10000^{2i/d}$:

$$\begin{pmatrix}\sin\omega(pos+k)\\\cos\omega(pos+k)\end{pmatrix}=\begin{pmatrix}\cos\omega k&\sin\omega k\\-\sin\omega k&\cos\omega k\end{pmatrix}\begin{pmatrix}\sin\omega\,pos\\\cos\omega\,pos\end{pmatrix}$$

These are the addition formulas of sine and cosine. The matrix depends only on the **distance** $k$, so it is easy for the model to learn *relative* positions ("the previous word").

**Why add and not concatenate?** It keeps the size at $d$. In practice it works, because the space is large enough to keep the two pieces of information apart.

```python
# [Adapted from Lab 4, section 2.5: attention does not know the order. Positional encoding added for these notes]
torch.manual_seed(0); d = 64
def positional_encoding(n, d):
    pos, i = torch.arange(n)[:, None], torch.arange(0, d, 2)
    PE = torch.zeros(n, d); angle = pos / 10000 ** (i / d)
    PE[:, 0::2], PE[:, 1::2] = torch.sin(angle), torch.cos(angle); return PE

vocab2 = ["the", "dog", "bites", "man"]; emb = nn.Embedding(4, d); W_Q, W_K, W_V = (nn.Linear(d, d, bias=False) for _ in range(3))
def self_attention(X): return (W_Q(X) @ W_K(X).T / math.sqrt(d)).softmax(-1) @ W_V(X)
def embed(s): return emb(torch.tensor([vocab2.index(w) for w in s.split()]))
a, b = embed("the dog bites the man"), embed("the man bites the dog"); PE = positional_encoding(5, d)
print("'dog' is the same in the two sentences, without positions:", torch.allclose(self_attention(a)[1], self_attention(b)[4], atol=1e-5))
print("'dog' is the same in the two sentences, with positions   :", torch.allclose(self_attention(a + PE)[1], self_attention(b + PE)[4], atol=1e-5))
plt.figure(figsize=(8, 2.6)); plt.imshow(positional_encoding(50, d).T, aspect="auto", cmap="RdBu"); plt.xlabel("position"); plt.ylabel("dimension"); plt.title("fast waves (top), slow waves (bottom)"); plt.show()
```

---
### 3.4 Self-attention, step by step (slides 41–49)

**What it is for.** In "The animal didn't cross the street because **it** was too tired", what is *it*? To represent *it* well, the network must look at *animal*:

!fig[42 0.4 0.17 0.85 0.85] While encoding "it", attention concentrates on "The animal".

**Queries, keys and values.** Think of a search engine:

- **Query** $q$: what I am looking for
- **Key** $k$: the title of each page, compared with the query
- **Value** $v$: the content of the page, what I receive

Each word plays the three roles, with three different learned projections:

$$q_i=x_iW^Q,\qquad k_i=x_iW^K,\qquad v_i=x_iW^V$$

**Why three matrices and not just $x$?** With $x_i\cdot x_j$ the score would be symmetric and each word would mostly match itself. But relations are not symmetric: *it* must look for *animal*, not the opposite.

!fig[46 0.42 0.03 0.97 1] The whole computation for the first word.

| Step | Formula | In the figure |
|---|---|---|
| 1. Project | $q_i,k_i,v_i$ | – |
| 2. Score | $q_i\cdot k_j$ | 112 and 96 |
| 3. Scale and softmax | $\alpha_{i,j}=\mathrm{softmax}_j\big(q_i\cdot k_j/\sqrt{d_k}\big)$ | $\div8$ → 14 and 12 → 0.88 and 0.12 |
| 4. Average | $z_i=\sum_j\alpha_{i,j}v_j$ | $0.88\,v_1+0.12\,v_2$ |

It is the same formula as Bahdanau, $z_t=\sum_j\alpha_{t,j}h_j$. There the decoder looked at the encoder. Here **a sequence looks at itself**.

**In matrix form**, with one word per row:

$$\boxed{\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V}$$

**Shapes:** $Q,K$ are $n\times d_k$, so $QK^\top$ is $n\times n$: one row per query, one column per key. The softmax is applied to each **row**. Multiplied by $V$ ($n\times d_v$), it gives $n\times d_v$: one new vector per word.

### 3.5 Why divide by $\sqrt{d_k}$? (a favourite question)

Suppose that the components of $q$ and $k$ are independent, with mean 0 and variance 1. Then

$$q\cdot k=\sum_{l=1}^{d_k}q_lk_l\quad\text{has mean }0\text{ and variance }d_k$$

because it is a sum of $d_k$ independent terms, each with variance 1. The typical size of a score is therefore $\sqrt{d_k}$. For large $d_k$ the scores are large, the softmax becomes almost **one-hot**, and there its **gradient is almost zero**. Dividing by $\sqrt{d_k}$ brings the variance back to 1.

```python
# [Adapted from Lab 4, sections 2.2 and 2.3]
torch.manual_seed(0); d_k = 256
q, K = torch.randn(d_k), torch.randn(10, d_k)
for name, u in [("not scaled", K @ q), ("scaled", K @ q / math.sqrt(d_k))]:
    p = u.softmax(0); J = torch.diag(p) - torch.outer(p, p)                     # derivative of the softmax
    print(f"{name:>10}: scores std {u.std():5.1f} | largest weight {p.max():.3f} | size of the gradient {J.norm():.4f}")

X = torch.randn(6, 16); Q, K, V = (nn.Linear(16, 16, bias=False)(X) for _ in range(3))
Z = (Q @ K.T / math.sqrt(16)).softmax(-1) @ V
print("same as PyTorch:", torch.allclose(Z, F.scaled_dot_product_attention(Q, K, V), atol=1e-6))
```

### 3.6 Multi-head attention (slides 50–51)

**The problem.** One attention gives one average. But a word may need several things at once: its subject, its adjective, the previous word.

**The idea.** Run $h=8$ attentions in parallel, each with its own matrices:

$$\mathrm{head}_i=\mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V),\qquad\mathrm{MultiHead}=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^O$$

!fig[51 0.1 0.2 0.96 0.87] Eight heads: split, attend, concatenate, mix.

- Each head works in a smaller space, $d_k=512/8=64$. So the **total cost is about that of one large head**.
- $W^O$ mixes the results of the heads.
- Nobody assigns the roles: the heads learn different relations by themselves.

### 3.7 The rest of the layer (slide 52)

!fig[52 0.46 0.12 1 0.92] One encoder layer.

**Add & Norm.** Around each sub-layer: $\mathrm{LayerNorm}(x+\mathrm{Sublayer}(x))$

- The **residual connection** lets gradients flow through many layers (as in ResNet). It also carries the positional information upwards.
- **LayerNorm** normalizes each token by itself, so it does not depend on the batch or on the length of the sentence (Lecture 6).

**Feed-forward network:** $\mathrm{FFN}(x)=W_2\,\mathrm{ReLU}(W_1x+b_1)+b_2$, with sizes 512 → 2048 → 512. It is applied to **each word separately**, with the same weights.

**A sentence to remember:** *in the attention, words exchange information; in the feed-forward, each word processes it alone.* The FFN is needed because attention is only a weighted average of the values, and without non-linearity many layers would add little.

### 3.8 The decoder (slides 53–55)

!fig[54 0.55 0.04 1 1] The complete Transformer.

**Two differences from the encoder**

**1. Masked self-attention.** A word must not see the words after it, because at test time they do not exist yet:

$$\mathrm{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}+M\Big)V,\qquad M_{ij}=\begin{cases}0&j\le i\\-\infty&j>i\end{cases}$$

Why $-\infty$? Because $e^{-\infty}=0$: the weight is exactly zero, and the others still sum to 1. Setting the weights to zero *after* the softmax would break the sum.

**2. Cross-attention** (encoder–decoder). **Queries come from the decoder, keys and values from the encoder.** It is Bahdanau's attention again.

| Attention | Q | K, V | Mask |
|---|---|---|---|
| Encoder self-attention | encoder | encoder | no |
| Decoder self-attention | decoder | decoder | **yes** |
| Cross-attention | **decoder** | **encoder** | no |

**Training and inference are different**

- **Training:** the whole target sentence enters at once, shifted right by one (`<s> I am a`), and the network predicts `I am a student` **in parallel**. The mask prevents cheating. It is teacher forcing.
- **Inference:** one word at a time. Each generated word becomes part of the input.

### 3.9 Results, costs and remedies (slides 56–58)

**The improvement.** English→German: **28.4 BLEU**, over 2 points above the best previous result (ensembles included). The large model trained in 3.5 days on 8 GPUs, a small fraction of the cost of the others.

**The costs**

- **Quadratic** in the length: twice the tokens, four times the scores.
- **Fixed context:** longer texts must be cut.
- **Needs a lot of data,** because it has few built-in assumptions.

!fig[58 0.06 0.3 0.96 0.82] Ways to compute fewer scores: local window, window + global tokens, groups of similar tokens.

| Model | Idea |
|---|---|
| **Longformer** | each token sees a local window, and a few global tokens see everything: linear cost |
| **Reformer** | hashing puts similar tokens in the same bucket; attention only inside the bucket |
| **Transformer-XL** | divide the text into segments and reuse the saved states of the previous one |

> **Say it at the oral.** Every word creates a query, a key and a value. The dot product of query and keys, divided by √d_k and passed through a softmax, gives the weights of an average of the values. Multi-head repeats this in parallel, and positions must be added because attention ignores order.

### 3.10 A small GPT, from scratch

The module and the block come from Lab 4. With `causal=True` we get a GPT, with `causal=False` a BERT or a ViT.

*One difference from the slides:* in this block LayerNorm is applied **before** each sub-layer (*pre-LN*, as in GPT-2 and ViT), because it trains more stably. The 2017 paper applies it after.

```python
# [From Lab 4, sections 2.7 and 3.2]
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, causal):
        super().__init__()
        self.n_heads, self.d_k, self.causal = n_heads, d_model // n_heads, causal
        self.W_Q, self.W_K, self.W_V, self.W_O = (nn.Linear(d_model, d_model) for _ in range(4))
        self.attn_matrix = None                                          # last attention matrix, kept for the plots

    def forward(self, x):                                                # x: (B, T, d_model)
        B, T, d_model = x.shape
        Q = self.W_Q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)        # (B, n_heads, T, d_k)
        K = self.W_K(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)           # (B, n_heads, T, T)
        if self.causal:
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~mask, float("-inf"))            # hide the future
        attn = scores.softmax(dim=-1); self.attn_matrix = attn.detach()
        return self.W_O((attn @ V).transpose(1, 2).reshape(B, T, d_model))        # concatenate the heads, then mix

class Block(nn.Module):
    """A pre-LN Transformer block, as in GPT-2 and ViT."""
    def __init__(self, d_model, n_heads, causal):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d_model), MultiHeadAttention(d_model, n_heads, causal)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))                                   # tokens talk to each other
        return x + self.mlp(self.ln2(x))                                 # each token thinks on its own
```

```python
# [Written for these notes: a character-level GPT on a few lines of text]
text = """attention lets every word look at every other word. the query asks, the key answers, the value is what we receive.
the encoder reads the sentence and the decoder writes the translation. the mask hides the future from the decoder.
a recurrent network reads one word at a time, and the gradient vanishes when the sentence is long.
a convolutional network looks at a small window, and many layers are needed to see the whole sentence.
the transformer reads all the words at the same time, so it must be told the position of every word.
"""
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}; data = torch.tensor([stoi[c] for c in text]); T = 48

class GPT(nn.Module):
    def __init__(self, V, d=96, heads=4, layers=3):
        super().__init__(); self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.Sequential(*[Block(d, heads, causal=True) for _ in range(layers)]); self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V)
    def forward(self, ids): return self.head(self.ln(self.blocks(self.tok(ids) + self.pos(torch.arange(ids.shape[1])))))

@torch.no_grad()
def generate(gpt, prompt, n, temperature=0.5):
    ids = [stoi[c] for c in prompt]
    for _ in range(n):
        logits = gpt(torch.tensor(ids[-T:])[None])[0, -1]                         # only the last position matters
        ids.append(torch.multinomial((logits / temperature).softmax(-1), 1).item())
    return "".join(chars[i] for i in ids)

torch.manual_seed(0); gpt = GPT(len(chars)); opt = torch.optim.AdamW(gpt.parameters(), lr=1e-3)
print("before training:", repr(generate(gpt, "the ", 50)))
for step in range(601):
    i = torch.randint(0, len(data) - T - 1, (32,)); ids = torch.stack([data[j:j + T + 1] for j in i])
    loss = F.cross_entropy(gpt(ids[:, :-1]).reshape(-1, len(chars)), ids[:, 1:].reshape(-1))      # predict the next character everywhere
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0: print(f"step {step}: loss {loss.item():.2f}")
print("after training :", repr(generate(gpt, "the ", 130)))
```

With so little text the network simply **memorizes** it. A real GPT does exactly the same training on an enormous amount of text, and there memorizing is not enough.

The **temperature** $\tau$ divides the logits before the softmax. A low value gives safe, repetitive text; a high one gives varied text with more mistakes.

---
## 4. Pre-training (slides 59–62)

**The problem.** Labelled data for language tasks are few, and Transformers need a lot.

**The idea.** Text contains its own labels: **hide a word and predict it** (*self-supervised learning*). Then:

1. **Pre-train** on a huge amount of raw text.
2. **Fine-tune** on the small labelled dataset of the task.

It is what ImageNet had done for vision.

!fig[62 0.06 0.3 0.97 0.85] The three families.

| | Encoder only | Decoder only | Encoder–decoder |
|---|---|---|---|
| Example | **BERT** | **GPT** | **T5, BART** |
| Sees | left **and** right | only the left (mask) | encoder: all; decoder: left |
| Training | predict the **hidden** words | predict the **next** word | reconstruct text from text |
| Good for | understanding: classification, features | generation | translation, summaries |

**BERT** ([Devlin et al.](https://arxiv.org/abs/1810.04805)) hides **15%** of the tokens. Of these, 80% become `[MASK]`, 10% a random word and 10% stay the same, so the network cannot rely on seeing `[MASK]`. A second task asks whether two sentences follow each other. BERT is *bidirectional*, so it cannot generate text naturally.

**GPT-3** ([Brown et al.](https://arxiv.org/abs/2005.14165)) has 175 billion parameters. It can do a new task from a few examples written **in the prompt**, with **no weight update** (*few-shot learning*).

---
## 5. Vision Transformers

### 5.1 Paper: ViT (2021, slides 63–70)

*Dosovitskiy et al., [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)*

**The problem.** In a CNN, distant parts of an image meet only after many layers. Attention would connect them at once, but with one token per **pixel** a 224×224 image has 50,176 tokens, and about 2.5 **billion** scores.

**The idea.** Cut the image into **patches of 16×16 pixels** and treat each as a word. Now there are $14\times14=196$ tokens.

!fig[67 0.14 0.19 0.9 0.85] ViT: patches, linear projection, positions, then a standard Transformer encoder.

**How it works**

$$\begin{aligned}
z_0&=[x_{class};\,x_p^1E;\,\dots;\,x_p^NE]+E_{pos}&&\text{tokens + positions}\\
z'_l&=\mathrm{MSA}(\mathrm{LN}(z_{l-1}))+z_{l-1}&&\text{attention + residual}\\
z_l&=\mathrm{MLP}(\mathrm{LN}(z'_l))+z'_l&&\text{MLP + residual}\\
y&=\mathrm{LN}(z_L^0)&&\text{read the class token}
\end{aligned}$$

1. **Patches.** $N=HW/P^2$ patches. Each has $P^2\cdot3$ numbers and is projected by a matrix $E$ to size $d$. (It is the same as a convolution with kernel and stride $P$.)
2. **[class] token.** One extra learned vector. It describes no patch, so in each layer it can **collect** information from all. At the end, only this token is read for the classification.
3. **Positions.** Learned, one per token.
4. **Encoder.** The standard one, with LayerNorm **before** each sub-layer.

**The key result: data matters**

!fig[70 0.5 0.08 0.94 0.62] ImageNet accuracy against the size of the pre-training dataset. Grey: ResNets (BiT). Coloured: ViT.

| Pre-training | Result |
|---|---|
| ImageNet, 1.3M images | ViT is a few points **below** ResNets of similar size |
| ImageNet-21k (14M), JFT (300M) | ViT **matches or beats** them |

**Why?** A CNN has assumptions built in, its **inductive bias**: nearby pixels are related (*locality*), and a pattern can be anywhere (*translation equivariance*). ViT must **learn** these from the data. With few images the assumptions help. With many, ViT is free to learn something better.

```python
# [ViT from Lab 4, section 4.3, shortened. The comparison on synthetic shapes is written for these notes]
def patchify(x, P):
    B, C, H, W = x.shape
    return x.view(B, C, H // P, P, W // P, P).permute(0, 2, 4, 1, 3, 5).reshape(B, (H // P) * (W // P), C * P * P)

class ViT(nn.Module):
    def __init__(self, P=4, size=28, d=48, heads=4, layers=3, classes=3):
        super().__init__(); N = (size // P) ** 2; self.P = P
        self.patch_embedding = nn.Linear(P * P, d)                                # the same map for every patch
        self.class_token = nn.Parameter(0.02 * torch.randn(1, 1, d))
        self.position_embedding = nn.Parameter(0.02 * torch.randn(1, N + 1, d))
        self.blocks = nn.Sequential(*[Block(d, heads, causal=False) for _ in range(layers)]); self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, classes)
    def forward(self, x):
        t = self.patch_embedding(patchify(x, self.P))
        t = torch.cat([self.class_token.expand(len(x), -1, -1), t], 1) + self.position_embedding
        return self.head(self.ln(self.blocks(t))[:, 0])                           # read the class token only

def shapes(n, size=28):
    """Noisy images with a square, a cross or a triangle in a random position."""
    X, y = 0.3 * torch.randn(n, 1, size, size), torch.randint(0, 3, (n,)); S = torch.zeros(3, 9, 9); r = torch.arange(9)
    S[0, 0], S[0, -1], S[0, :, 0], S[0, :, -1] = 1, 1, 1, 1; S[1, 4], S[1, :, 4] = 1, 1; S[2, -1], S[2, :, 0] = 1, 1; S[2, r, r] = 1
    for i in range(n): a, b = torch.randint(0, size - 9, (2,)); X[i, 0, a:a + 9, b:b + 9] += 1.5 * S[y[i]]
    return X, y

def cnn(): return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 3))
torch.manual_seed(0); Xt, yt = shapes(1000); Xa, ya = shapes(10000); res = {"CNN": [], "ViT": []}; sizes = [100, 1000, 10000]
for n in sizes:
    for name, make in [("CNN", cnn), ("ViT", ViT)]:
        torch.manual_seed(0); m = make(); opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        for _ in range(700):
            i = torch.randint(0, n, (64,)); loss = F.cross_entropy(m(Xa[i]), ya[i]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): res[name].append((m(Xt).argmax(1) == yt).float().mean().item())
print("training images:", sizes); [print(k, [f"{v:.0%}" for v in r]) for k, r in res.items()];
```

> **Say it at the oral.** ViT has little inductive bias: no locality and no translation equivariance. With little data it loses to CNNs, with a lot of data it wins.

---
### 5.2 Paper: DeiT (2021, slides 71–74)

*Touvron et al., [arXiv:2012.12877](https://arxiv.org/abs/2012.12877)*

**The problem.** ViT needs hundreds of millions of images, which few people have.

**The idea.** (1) The same architecture, trained on **ImageNet only**, on one machine in less than 3 days, with strong augmentation and regularization. (2) Learn from a **teacher**.

**Knowledge distillation** (Hinton et al., 2015): a *student* imitates an already trained *teacher*.

$$\mathcal L_{soft}=(1-\lambda)\,\mathcal L_{CE}(\sigma(z^S),y^*)+\lambda\tau^2\,\mathrm{KL}\big(\sigma(z^S/\tau),\sigma(z^T/\tau)\big)$$
$$\mathcal L_{hard}=\tfrac12\mathcal L_{CE}(\sigma(z^S),y^*)+\tfrac12\mathcal L_{CE}(\sigma(z^S),y^T),\qquad y^T=\arg\max z^T$$

- $z^S,z^T$: logits of student and teacher. $y^*$: true label.
- **Soft:** imitate the whole distribution. "Cat 70%, lynx 25%" teaches that the two are similar, which a label cannot say. The temperature $\tau>1$ makes the small probabilities visible. The factor $\tau^2$ compensates for the gradients, which the temperature makes about $\tau^2$ times smaller.
- **Hard:** use the teacher's answer as a second label. It is simpler, and here it works **better**.

**The distillation token.** A second special token next to the class token. Its output must match the **teacher's** label, while the class token must match the true one. At test time the two predictions are added.

!fig[73 0.58 0.1 0.97 0.93] The class token learns from the labels, the distillation token from the teacher.

**Why a CNN as teacher?** It works better than a Transformer teacher, probably because the student inherits the CNN's **inductive bias** through distillation.

**The improvement.** 83.1% on ImageNet without external data, up to **85.2%** with distillation (best model in the paper).

---
### 5.3 Paper: Swin Transformer (2021, slides 75–78)

*Liu et al., [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)*

**The problem.** ViT has (1) **quadratic cost** in the number of patches, and (2) a **single low-resolution** map, which is not good for detection and segmentation, where objects have different sizes.

!fig[75 0.525 0.33 1 0.8] Swin (left) builds maps at several resolutions, like a CNN. ViT (right) has only one.

**Idea 1: attention in local windows.** Divide the map into windows of $M\times M$ patches ($M=7$) and attend only inside each. For a map of $h\times w$ patches with $C$ channels:

$$\Omega(\mathrm{MSA})=4hwC^2+2(hw)^2C\qquad\to\qquad\Omega(\mathrm{W\text{-}MSA})=4hwC^2+2M^2hwC$$

The first is **quadratic** in the image size $hw$, the second is **linear**, because $M$ is fixed.

**Idea 2: shifted windows.** With fixed windows, patches of different windows would never communicate. So in the next layer **the windows are shifted** by half a window:

!fig[76 0.05 0.17 0.96 0.8] The new windows cross the old borders and connect neighbouring windows.

Layers alternate between regular (W-MSA) and shifted (SW-MSA) windows.

**Idea 3: patch merging.** Between stages, join each group of $2\times2$ neighbouring patches: half the resolution, twice the channels, exactly as in a CNN.

!fig[77 0.02 0.28 0.98 0.78] The four stages, and two successive blocks with regular and shifted windows.

**The improvement.** 87.3% on ImageNet-1K (with ImageNet-22K pre-training), and state of the art in detection and segmentation when it was published. It is a **general backbone**.

**A remark.** Windows, hierarchy and locality are the ideas of CNNs, brought back into Transformers. ConvNeXt (Lecture 8) made the opposite trip.

| | CNN | ViT | Swin |
|---|---|---|---|
| Who sees whom | neighbours | everybody | the window, then the shifted window |
| Resolution | hierarchical | single | hierarchical |
| Cost in the number of patches | linear | quadratic | linear |
| Inductive bias | strong | weak | medium |

---
## 6. Exam practice

<details><summary><b>1. Why replace RNNs?</b></summary>

They are sequential, so they cannot be parallelized over time. Information crosses O(n) steps, so gradients vanish. Self-attention connects every pair of words in one step and works in parallel, at a cost quadratic in the length.
</details>

<details><summary><b>2. Explain self-attention.</b></summary>

Each token gives a query, a key and a value through three learned matrices. The scores are the dot products of the query with all the keys, divided by √d_k. A softmax gives the weights, and the output is the weighted average of the values: softmax(QKᵀ/√d_k)·V.
</details>

<details><summary><b>3. Why divide by √d_k?</b></summary>

With independent components of variance 1, the dot product has variance d_k. Large scores saturate the softmax, whose gradient becomes nearly zero. Dividing by √d_k brings the variance back to 1.
</details>

<details><summary><b>4. Why are positional encodings necessary?</b></summary>

Attention is a weighted sum and does not depend on the order of the tokens. Sines and cosines of different frequencies identify each position, and a shift by k is a rotation, so relative positions are easy to learn.
</details>

<details><summary><b>5. Why several heads?</b></summary>

Each head can learn a different relation in its own subspace. With d_k = d/h the total cost is similar to a single head.
</details>

<details><summary><b>6. Which attentions are in the Transformer?</b></summary>

Encoder self-attention (Q, K, V from the encoder), masked self-attention in the decoder (it cannot see the future), and cross-attention (Q from the decoder, K and V from the encoder).
</details>

<details><summary><b>7. How does the mask work?</b></summary>

It adds −∞ to the scores of the future positions before the softmax, so their weights are exactly 0 and the others sum to 1. In training, this allows predicting all the positions in parallel without cheating.
</details>

<details><summary><b>8. Compare BERT and GPT.</b></summary>

BERT is an encoder: bidirectional, trained to predict hidden words, good for understanding. GPT is a decoder: it sees only the left, is trained to predict the next word, and is good for generation.
</details>

<details><summary><b>9. How does ViT work, and why does it need many data?</b></summary>

The image is divided into 16×16 patches, each projected to a vector. A class token and positional embeddings are added, and a standard encoder follows. The class token is read for classification. ViT has no built-in locality or translation equivariance, so it must learn them from data.
</details>

<details><summary><b>10. What does DeiT add?</b></summary>

A training recipe with ImageNet only and distillation from a CNN teacher through a distillation token, which learns the teacher's hard label. The student inherits part of the CNN's inductive bias.
</details>

<details><summary><b>11. What does Swin add?</b></summary>

Attention inside local windows (linear cost), windows shifted in alternate layers so that they communicate, and patch merging for hierarchical maps, useful for detection and segmentation.
</details>

<details><summary><b>12. What is a TCN, and what is its receptive field?</b></summary>

A 1D convolutional network with causal, dilated convolutions and residual blocks. r = 1 + (k − 1)·Σd_l. With dilations that double, it grows exponentially with depth.
</details>

<details><summary><b>13. What are the main ideas of ConvS2S?</b></summary>

Convolutional encoder and decoder, position embeddings, gated linear units A ⊗ σ(B), causal decoder and attention in every decoder layer. It was better than GNMT and 9.3 times faster in generation.
</details>

---
## Sources

**Papers opened while writing:** [TCN](https://arxiv.org/abs/1803.01271), [ConvS2S](https://arxiv.org/abs/1705.03122), [Transformer](https://arxiv.org/abs/1706.03762), [BERT](https://arxiv.org/abs/1810.04805), [GPT-3](https://arxiv.org/abs/2005.14165), [ViT](https://arxiv.org/abs/2010.11929), [DeiT](https://arxiv.org/abs/2012.12877), [Swin](https://arxiv.org/abs/2103.14030).

**Cited as on the slides, not opened:** [Hinton et al. 2015, distillation](https://arxiv.org/abs/1503.02531); Longformer; Reformer; Transformer-XL; T5; BART; J. Alammar, [The illustrated Transformer](https://jalammar.github.io/illustrated-transformer/), source of many figures.

**Further reading:** Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 12.

**Code:** cells marked *Lab 4* come from the course labs (D. Berasi). Cells marked *Written for these notes* do not.
