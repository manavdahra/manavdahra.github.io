## Does it understand, or did it find a shortcut?

The letters `a`, `b`, `c` and `d` can be ordered in 24 different ways: `abcd`, `abdc`, `acbd` and so on. Each ordering is called a **permutation**. I trained a very small transformer to write all 24 of them, one after another:

```text
> abcd abdc acbd acdb adbc adcb bacd ... dcba.
```

It learns to do this perfectly, even for letters it has never seen together. So it is tempting to say that the model understands permutations.

> But does it really understand permutations, or did it find a shortcut ?

The accuracy alone can't answer this question. We have to open up the model and look at what it is doing, which is what **mechanistic interpretability** is about. I first tried this experiment in August 2024 and left the answer unexplained. In this post I will finish the job.

Here is a preview of what we will find: the parts of the model, the two circuits inside its attention head, and the steps it takes to pick a letter (you can click on the image to enlarge it). Don't worry if it doesn't make sense yet, we will go through each part.

<a href="/aiml/permutation-circuit/overview.png" target="_blank"><img src="/aiml/permutation-circuit/overview.png" alt="Four panels: the parts of the one-head transformer, a heatmap of the QK circuit scores by position, a heatmap of the OV circuit with a clean diagonal, and a flowchart of how the model copies the letter c from position 10" style="width:100%;border-radius:8px;"></a>

## The setup

### The data

Each training example is one full list of 24 permutations, made from 4 characters picked at random from `a-z`, `A-Z` and `0-9`. Every letter, space, `>` and `.` is one token, which gives us sequences of 122 tokens.

```python
def build_slots(n):
    terms = itertools.permutations(range(n))
    return torch.tensor([-1, -1] + [s for t in terms for s in (*t, -1)])

slot = build_slots(4)
T = len(slot)    # 122

def make_sequences(letters):
    """letters: (batch, 4) token ids -> (batch, T) token ids"""
    x = torch.full((len(letters), T), SPACE)
    x[:, 0], x[:, -1] = 0, DOT    # token 0 is ">"
    x[:, slot >= 0] = letters[:, slot[slot >= 0]]
    return x
```

Here `slot[p]` says which of the 4 letters sits at position `p`, or `-1` if it is not a letter. The same `slot` is used for every example, only the letters change.

There are 557,845 possible sets of 4 letters. I kept 500 of them aside for testing and never trained on them.

Two things to notice here:

1. **The letters change** from one example to the next.
2. **The order never changes.** The second word always swaps the last two letters of the first word, and so on.

Keep the second point in mind, it turns out to be important!

### The model

The model has **one attention head in one layer**, and no MLP. That is 65,921 parameters in total. Big models have many heads stacked in many layers, but here there are very few places for the answer to hide.

If $x_i$ is the vector for the token at position $i$ (its token embedding plus its position embedding, after layer norm), then the head computes:

$$
A = \text{softmax}\left( \frac{Q K^T}{\sqrt{d_{head}}} \right), \qquad \text{out}_i = \sum_{j \leq i} A_{ij} \, W_O W_V \, x_j
$$

Here $A_{ij}$ is the **attention weight**: how much position $i$ looks at position $j$, from 0% to 100%. The $j \leq i$ means that the head can only look back. Looking ahead would be cheating.

In PyTorch, the forward pass looks like this:

```python
def forward(self, x, pattern=None):
    L = x.shape[1]
    resid = self.W_E(x) + self.W_pos(torch.arange(L))
    z = self.ln1(resid)
    if pattern is None:
        scores = self.W_Q(z) @ self.W_K(z).transpose(1, 2) / math.sqrt(self.h)
        future = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
        pattern = scores.masked_fill(future, -1e9).softmax(-1)
    out = resid + self.W_O(pattern @ self.W_V(z))
    return self.W_U(self.ln_final(out)), pattern
```

Notice the optional `pattern` argument. It lets us hand the model a ready-made attention pattern instead of letting it choose one. We will use it later to test our idea.

The two formulas above split the work of the head into two separate questions, following the framework from [Anthropic's Transformer Circuits work](https://transformer-circuits.pub/2021/framework/index.html):

| Circuit | Question it answers |
|---|---|
| **QK circuit** | **Where** does the head look? |
| **OV circuit** | **What** does it do with the token it finds? |

If we can answer both, then we can explain the model.

### Training

I trained 3 copies of the model for 3,000 steps with AdamW, each from a different random start, to check that the findings are not just luck. The first word is not scored, because its letters are random and nobody could guess them.

```python
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.99))

for step in range(3000):
    # 4 random sets of letters, each one turned into a full list
    letters = torch.tensor([rng.choice(train_sets) for _ in range(4)])
    x = make_sequences(letters)

    logits, _ = model(x)
    guesses = logits[:, FIRST:-1]    # skip the random first word
    targets = x[:, FIRST + 1:]       # the next token at every position
    loss = F.cross_entropy(guesses.reshape(-1, V), targets.reshape(-1))

    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
```

Here `FIRST` is the first position whose next token can be predicted, and `V` is the number of possible tokens (65).

<iframe src="/notebooks/plots/permutation_loss.html" title="Training loss of the three models" width="100%" height="450px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

All 3 models reach **100%** accuracy on the 500 sets of letters they never saw in training. So they didn't memorise the *letters*. What did they learn instead?

## Where does the head look?

Let's take an example. The model has to fill in the `?`:

```text
> abcd abdc acbd a?
```

The answer is `c`. The arcs below show which earlier tokens each model looked at to predict it. Thicker arcs mean more attention, and `_` stands for a space.

<iframe src="/notebooks/plots/permutation_arcs.html" title="Attention arcs of the three models when predicting the letter c" width="100%" height="500px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

All 3 models look at an earlier copy of the letter they need. But they don't agree on *which* copy: Model 1 looks at the `c` in the second word, while Models 2 and 3 look at the `c` in the first word. We will come back to this.

### Try it yourself

Point at any token (or tap it) to see where the head looked to predict it. Then switch the letters from `abcd` to `wxyz`.

> Do the arrows move ?

<iframe src="/notebooks/plots/permutation_explorer.html" title="Interactive view of where the head looks" width="100%" height="370px" frameborder="0" style="border: none; border-radius: 8px;"></iframe>

They stay in almost the same places, even though all the letters are different. This is our first hint.

### The whole pattern at once

The next plot shows many predictions together. Each row is one token being predicted, and the bright squares are where the head looked.

<iframe src="/notebooks/plots/permutation_pattern.html" title="Attention pattern of Model 1" width="100%" height="680px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

Most of the bright squares fall in a few columns. Model 1 has its favourite places, and it keeps going back to them. For example, it reads the `c` at the end of the second word again and again.

## What decides where it looks? (QK circuit)

The head could choose where to look in two ways:

1. **By position:** "look at place number 10".
2. **By letter:** "look for a `c`".

We can write this down with matrices. The score that position $i$ gives to position $j$, before the softmax, is:

$$
S_{ij} = \frac{x_i^T \, W_Q^T W_K \, x_j}{\sqrt{d_{head}}}
$$

The matrix in the middle, $W_Q^T W_K$, is the QK circuit. It takes the token we look from and the token we look at, and returns a single number.

Each $x$ is the sum of a token embedding and a position embedding, so we can multiply this out and look at the two parts we care about separately:

$$
\begin{aligned}
\text{QK}_{position} &= \frac{W_{pos} \, W_Q^T W_K \, W_{pos}^T}{\sqrt{d_{head}}}\\[1em]
\text{QK}_{letter} &= \frac{W_E \, W_Q^T W_K \, W_E^T}{\sqrt{d_{head}}}
\end{aligned}
$$

where $W_E$ is the token embedding and $W_{pos}$ is the position embedding, with one row per token or position. The first table scores every pair of positions, and the second one scores every pair of letters.

In code, both tables come from the same function:

```python
@torch.no_grad()
def qk_circuit(m, x):
    # layer norm is treated as a fixed scale: its typical size on real inputs
    size = (m.W_E(x) + m.W_pos(torch.arange(T))).std(-1).mean()

    def score(v):
        z = (v - v.mean(-1, keepdim=True)) / size * m.ln1.weight
        return z @ m.W_Q.weight.T @ m.W_K.weight @ z.T / math.sqrt(m.h)

    by_position = score(m.W_pos.weight)
    by_letter = score(m.W_E.weight[3:])    # skip ">", space and "."
    return by_position, by_letter
```

For the plot, I also hide the future positions and subtract the mean of each row, because softmax only cares about the differences within a row.

In the plot below, yellow means "look here more", blue means "look here less" and dark means "don't care". Both sides use the **same colour scale**, so we can compare them directly.

<iframe src="/notebooks/plots/permutation_qk.html" title="QK circuit of Model 1, split by position and by letter" width="100%" height="450px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

The left side is full of strong colours, while the right side is almost empty. Here is the typical size (standard deviation) of the scores in all 3 models:

| Model | Score by position | Score by letter |
|---|---|---|
| 1 | 2.29 | 0.42 |
| 2 | 2.41 | 0.41 |
| 3 | 2.14 | 0.41 |

The position scores are more than 5 times larger. So the head mostly decides where to look by **position**, and hardly cares which letters are there.

<details>
    <summary>A caveat about this split</summary>
    Multiplying out the full score also gives two mixed parts, $W_{pos} W_Q^T W_K W_E^T$ and $W_E W_Q^T W_K W_{pos}^T$, where a position is compared with a letter. They are not shown here. The bias terms are also left out, and layer norm is treated as a fixed scale. So this plot is a strong hint and not a proof, which is why I test the idea directly further below.
</details>

## What does it do with the letter it finds? (OV circuit)

Now we know where the head looks. The OV circuit tells us what happens next. We can multiply the matrices along the path from the input token to the output scores:

$$
\text{OV} = W_U \, W_O \, W_V \, W_E^T
$$

where $W_E$ is the same token embedding as before and $W_U$ is the unembedding. This gives a single table that says: if the head looks at this letter, how much does it push the model to write that letter?

```python
@torch.no_grad()
def ov_circuit(m):
    W_U, W_O, W_V, W_E = (w.weight for w in (m.W_U, m.W_O, m.W_V, m.W_E))
    ov = W_U @ W_O @ W_V @ W_E.T               # (output, input)
    return (ov - ov.mean(0, keepdim=True)).T   # rows = token looked at
```

<iframe src="/notebooks/plots/permutation_ov.html" title="OV circuit of the three models" width="100%" height="350px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

There is a clean diagonal in all 3 models. For every one of the 62 letters and digits, the character that gets the biggest push is the same one the head is looking at. In other words, the head simply **copies** what it finds.

## Putting the two circuits together

We now have a complete idea of what the model does: *go to a memorised position, and copy the letter you find there*. For our example, Model 1 does this:

```mermaid
flowchart TD
    A["Fill in the ? in<br/>abcd abdc acbd a?"] --> B["QK circuit: where do I look?<br/>For this place in the list, look at position 10"]
    B --> C["Position 10 is the last letter<br/>of the second word: c"]
    C --> D["OV circuit: what do I do with it?<br/>Copy it"]
    D --> E["Write c"]
```

If we change the letters to `wxyz`, the model looks at the same position, finds a `y` and copies it. That is correct again, and it didn't need to know anything about the letters.

## Testing the idea

Plots can fool us, so I didn't want to stop here. If the idea is right, then it should survive these tests:

1. **Right letter:** how much of the attention lands on copies of the letter that the model needs?
2. **Swap the letters:** does the head look at the same places for `abcd` and `wxyz`? A correlation of 1 means exactly the same.
3. **Freeze the attention:** average the attention over the 500 test examples, and force the model to use that one fixed pattern for every input. If the model was reading the letters to decide where to look, this should break it.

The third test is only a few lines, thanks to the `pattern` argument from before:

```python
@torch.no_grad()
def accuracy(model, x, pattern=None):
    logits, _ = model(x, pattern)
    guesses = logits[:, FIRST:-1].argmax(-1)    # skip the random first word
    return (guesses == x[:, FIRST + 1:]).float().mean().item()

with torch.no_grad():
    frozen = model(test_x)[1].mean(0)    # average over the 500 test examples

accuracy(model, test_x, frozen.expand(len(test_x), T, T))
```

Here are the results of all three tests:

| Model | Attention on the right letter | Correlation, `abcd` vs `wxyz` | Accuracy with frozen attention |
|---|---|---|---|
| 1 | 99.63% | 0.982 | **100%** |
| 2 | 99.57% | 0.991 | **100%** |
| 3 | 99.65% | 0.997 | **100%** |

The last column is the strongest evidence. The first two tests only *observe* the model, but the third one *intervenes* on it. We took away its ability to choose where to look based on the letters, and it didn't lose anything. Position alone is enough.

## Is there a neat rule behind the positions?

> Maybe the model didn't memorise each position separately, but found some repeating rule for them ?

A [Fourier transform](https://en.wikipedia.org/wiki/Fourier_transform) can help us check. It shows which repeating patterns something is made of, like finding the notes in a piece of music. If the position embeddings followed a neat rule, we would see a few tall peaks and almost nothing else. The dashed line shows what we would get if there was no pattern at all.

<iframe src="/notebooks/plots/permutation_fourier.html" title="Fourier spectrum of the position embeddings" width="100%" height="420px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

The tallest peak is at 5 tokens, which is the length of one word plus a space. So the models did pick up where words begin and end. But that peak holds only 4-5% of the total, and the rest is spread over everything else. This looks more like a memorised table than a neat rule.

## So, does it understand permutations?

> Short answer - no. It memorised **where to look**, and it copies the letter it finds there.

It is like a student who memorised "the answer to question 18 is the same as the answer to question 10". They get full marks, but they never learned the subject.

### Why did it memorise?

Because I made it easy. The permutations are always listed in the same order, so the right place to look never changes. The model found the simplest solution that works, and nothing in the training pushed it to find anything smarter.

### Why do the 3 models look at different places?

By the time the model needs a `c`, there are usually several earlier `c`s in the list. Copying any of them gives the right answer, so each model settled on its own favourites. When predicting a letter, two models share their main source only 29% to 47% of the time, depending on the pair.

I find this quite interesting. All 3 models have the same perfect score and the same mechanism, but the details inside are different. If I had looked at just one of them, I could have mistaken its favourite positions for something meaningful.

## Summary

- A one-head transformer can list all 24 permutations of 4 letters with 100% accuracy, even for sets of letters it has never seen.
- The QK circuit picks **where** to look, almost entirely by position. The OV circuit **copies** the letter it finds there.
- Freezing the attention to one fixed pattern doesn't hurt the accuracy at all, so the model doesn't need to read the letters to know where to look.
- A perfect score doesn't mean that the model understands. The score says *that* it works, and the circuits show *how* it works.
- The training data decides what a model learns. If the order never changes, memorising is enough.

Keep in mind that I only tested one small model design, trained 3 times, on 4 letters. Bigger models or different data could behave differently.

The full notebook with code and plots is available [here](https://github.com/manavdahra/mech-interp/blob/main/permutation/permutation_circuit.ipynb).

> What would happen if we shuffle the order of the permutations, so that memorising positions no longer works?

I don't know the answer yet, but it would be a nice experiment to try next. Stay tuned!
