## Multi-class classification

In the post on [Logistic regression](/blog/aimlj-5-logistic-regression), I showed how to build a model that answers a yes/no question: is this tumor `malignant` or `benign`? But a lot of interesting problems don't have just two answers. Which digit is written in this image? Which language is this sentence in? Which word comes next?

In this post I will extend logistic regression to handle any number of classes. We will derive the loss function from first principles, like we did in the earlier posts, and then use it to train a small neural network that reads handwritten digits from the [MNIST dataset](https://huggingface.co/datasets/ylecun/mnist).

Here is a preview of what we will end up with: the predictions of the model, its training curves, and the decision boundaries between the 10 digits (you can click on the image to enlarge it).

<a href="/aiml/multiclass-classification/overview.png" target="_blank"><img src="/aiml/multiclass-classification/overview.png" alt="Three panels: 20 handwritten digits with the model's predictions, the training loss and test accuracy over 50 epochs, and a 2-D slice showing the decision boundaries between all 10 digits" style="width:100%;border-radius:8px;"></a>

> I did promise to talk about the Bias-Variance tradeoff next. We will get there, and the results at the end of this post turn out to be a good motivation for it.

Formally, we can say that:

$x \in \R^n$ and $y \in \{1, 2, \ldots, K\}$ where $K > 2$ is the number of classes.

### Why not train one logistic regression per class?

A natural first thought is to reuse what we already have: train $K$ separate classifiers, where the first one answers "is it a 0?", the second one answers "is it a 1?" and so on. This is a real technique called *one-vs-rest*, and it can work well. But the classifiers know nothing about each other. One may say "90% sure it is a 4" while another says "80% sure it is a 9", and these numbers don't form a probability distribution.

What we want instead is a single model that outputs $K$ probabilities which always sum to $1$, so that being more confident in one class means being less confident in the others.

## From scores to probabilities

Like before, we start with the linear part. The difference is that every class $i$ now gets its own parameter vector $\theta_i$, and therefore its own score:

$$
z_i = \theta_i^T x
$$

These raw scores are called **logits**. They can be any real number, so they are not probabilities yet. We need a function which makes them all positive and makes them sum to $1$.

Exponentiating takes care of the first requirement, and dividing by the total takes care of the second. This gives us the **softmax** function:

$$
p_i = p(y = i|x;\theta) = \frac{e^{z_i}}{\sum_{k=1}^{K} e^{z_k}}
$$

> You may ask, how is this related to the sigmoid ?

<details>
    <summary>Click here to see softmax turn into sigmoid</summary>

    Take $K = 2$ and divide the numerator and denominator by $e^{z_1}$:

    $$
    p_1 = \frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)
    $$

    This is the sigmoid function applied to the difference of the two scores. So logistic regression is simply softmax with two classes.
</details>

## Maximum likelihood estimation connection

Now that we have a probability distribution, we already know the recipe for finding a loss function. For a dataset of $N$ examples, assuming they are i.i.d., the likelihood of observing all the labels is:

$$
L(\theta) = \prod_{j=1}^{N} p(y^{(j)}|x^{(j)};\theta)
$$

Here $x^{(j)}$ is the $j$-th example and $y^{(j)}$ is its true class. Taking the $\log$ and flipping the sign gives us the negative log-likelihood, which we want to minimise:

$$
\begin{aligned}
\mathcal{L}(\theta) &= -\sum_{j=1}^{N} \log p(y^{(j)}|x^{(j)};\theta)\\
&= -\sum_{j=1}^{N} \left( z_{y^{(j)}}^{(j)} - \log \sum_{k=1}^{K} e^{z_k^{(j)}} \right)
\end{aligned}
$$

> This is exactly the **cross-entropy loss**. Just like MSE and BCE in the earlier posts, it isn't an arbitrary choice. It falls out of maximum likelihood estimation.

The loss only looks at the probability that the model gave to the *true* class. If that probability is close to $1$ the loss is close to $0$, and if it is close to $0$ the loss blows up. Being confidently wrong is very expensive.

### Computing the gradient

Let's take a single example and differentiate its loss with respect to one of the scores $z_i$. The first term $z_y$ contributes $1$ only when $i$ is the true class, so we write it as $y_i$, which is the $i$-th entry of the one-hot vector $\mathbf{y}$ ($1$ for the true class and $0$ everywhere else):

$$
\frac{\partial \mathcal{L}}{\partial z_i} = -\left( y_i - \frac{e^{z_i}}{\sum_{k=1}^{K} e^{z_k}} \right) = p_i - y_i
$$

Notice how the derivative of the $\log \sum$ term is the softmax itself. Since $z_i = \theta_i^T x$, the chain rule only adds a factor of $x$. Summing over all the examples gives:

$$
\boxed{\frac{\partial \mathcal{L}}{\partial \theta_i} = \sum_{j=1}^{N} \left( p_i^{(j)} - y_i^{(j)} \right) x^{(j)}}
$$

> Does it look familiar? It is the same *error times input* form that we got for linear regression and logistic regression. The only thing that changes is how we make the prediction.

### A small example

Let's put some numbers in. Imagine we have only three classes: the digits 1, 2 and 3. The image shows a **2**, and the model outputs the scores $z = [1.0, 2.0, 0.5]$:

| Class | $z_i$ | $e^{z_i}$ | $p_i$ | $y_i$ | $p_i - y_i$ |
|---|---|---|---|---|---|
| 1 | 1.0 | 2.72 | 0.23 | 0 | 0.23 |
| **2** | 2.0 | 7.39 | 0.63 | 1 | -0.37 |
| 3 | 0.5 | 1.65 | 0.14 | 0 | 0.14 |

The loss is $-\log(0.63) \approx 0.46$. Gradient descent moves against the gradient, so it raises the score of the 2 and lowers the scores of the 1 and the 3. The errors in the last column also sum to $0$: the model can only become more confident in one class by taking probability away from the others.

## Adding a hidden layer

So far our model is linear, and it is called **softmax regression**. We can make it more powerful by putting a hidden layer in front of it:

$$
h = \text{ReLU}(W_1 x + b_1), \qquad z = W_2 h + b_2
$$

> Do we need to derive everything again ? 

No, and this is the nice part. The last layer is still softmax regression, except that its input is $h$ instead of the raw pixels $x$. The loss is the same, the error $\mathbf{p} - \mathbf{y}$ is the same, and backpropagation carries that error back to $W_1$ using the chain rule.

The ReLU in the middle is important. Without it the two layers would collapse into one, because $W_2 (W_1 x) = (W_2 W_1) x$ is still a linear function of $x$.

> But how much more powerful does one hidden layer really make the model ?

There is a famous result about this, called the [Universal approximation theorem](https://en.wikipedia.org/wiki/Universal_approximation_theorem). At a high level, it says that a network with a single hidden layer and a non-linear activation like ReLU can approximate any continuous function (on a bounded region) as closely as we like, as long as the hidden layer has enough neurons. A linear model can never do that, no matter how many parameters we give it.

It is worth being careful about what the theorem does *not* say. It tells us that good weights exist, but not how many neurons we need, or that gradient descent will find those weights.

## Pre-processing the dataset

MNIST has 60,000 training images and 10,000 test images. Each one is a $28 \times 28$ grayscale picture of a digit from 0 to 9, so $K = 10$. Before training, every image goes through these steps:

1. Scale the pixels from $[0, 255]$ to $[0, 1]$.
2. Normalise them with $x' = (x - \mu) / \sigma$, where $\mu = 0.1307$ and $\sigma = 0.3081$ are computed on the **train split only**, for the same reason as in the logistic regression post.
3. Flatten the grid into a vector of $28 \times 28 = 784$ numbers, because a linear layer expects a vector.

```python
IMG_TX = v2.Compose([
    v2.PILToTensor(),
    v2.ToDtype(dtype=t.float32, scale=True),    # scale=True: uint8 [0,255] -> float [0,1]
    v2.Normalize((mean,), (std,))               # normalise
])

def transform_data(batch):
    batch["image"] = [IMG_TX(img).flatten() for img in batch["image"]]

    return batch

ds = ds.with_transform(transform_data)
cached = {split: list(ds[split]) for split in ds}
```

The transforms come from [torchvision.transforms.v2](https://docs.pytorch.org/vision/stable/transforms.html).

The last line of the code matters more than it looks. `with_transform` is lazy, which means that the images are processed again every time they are read. MNIST easily fits in memory, so we can transform every image once and reuse the results. On my machine this took the training time from almost 4 minutes to about 11 seconds, without changing the results.

## The model in PyTorch

```python
class DigitClassifier(Module):

    def __init__(self, in_feat=784, out_feat=10):
        super().__init__()
        self.linear1 = Linear(in_features=in_feat, out_features=64)
        self.relu = ReLU()
        self.linear2 = Linear(in_features=64, out_features=out_feat)

        t.nn.init.kaiming_normal_(self.linear1.weight)
        t.nn.init.kaiming_normal_(self.linear2.weight)

    def forward(self, x: t.Tensor) -> t.Tensor:
        h = self.linear1(x)
        h = self.relu(h)
        return self.linear2(h)
```

This is a direct translation of the two equations above, with 64 hidden neurons and 50,890 parameters in total. Each [Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) layer holds a weight matrix $W$ and a bias $b$, and [ReLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html) is the non-linearity between them. The weights are initialised with [kaiming_normal_](https://docs.pytorch.org/docs/stable/nn.init.html#torch.nn.init.kaiming_normal_), which picks their scale so that the signal neither fades nor blows up as it passes through ReLU layers.

> Where did the softmax go ?

<details>
    <summary>Click here to expand</summary>
    PyTorch's <a href="https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html">CrossEntropyLoss</a> expects raw logits and applies the (log-)softmax itself. If we also add a softmax to the model, it gets applied twice. The code still runs without any errors, but the probabilities get squashed together and the gradients become weaker. This makes it an easy bug to miss.
</details>

## Training loop

The training loop has the same skeleton as before. We go over the training data in batches of 512 using a [DataLoader](https://docs.pytorch.org/docs/stable/utils/data.html#torch.utils.data.DataLoader), and use [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) with the [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) optimizer (`lr=1e-3`):

```python
for batch in train_data:
    input = batch["image"].to(device)
    target = batch["label"].to(device)
    output = model(input)
    loss = ce_loss(output, target)

    optim.zero_grad()
    loss.backward()
    optim.step()
```

After every epoch, we measure the accuracy on the test images. The predicted digit is the one with the highest probability:

$$
\hat{y} = \argmax_i \; p_i
$$

## Results

Here is what training for 50 epochs looks like:

```
Epoch: 5,  Loss: 0.1247 Accuracy: 0.9597
Epoch: 10, Loss: 0.0696 Accuracy: 0.9706
Epoch: 20, Loss: 0.0300 Accuracy: 0.9776
Epoch: 30, Loss: 0.0145 Accuracy: 0.9749
Epoch: 40, Loss: 0.0062 Accuracy: 0.9756
Epoch: 50, Loss: 0.0034 Accuracy: 0.9748
```

<iframe src="/notebooks/plots/multiclass_loss_curves.html" width="100%" height="500px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

The model reaches about **97.5%** accuracy on images it has never seen. To put that in perspective, always guessing the most common digit gives about 11%, and softmax regression without the hidden layer reaches about 92-93%. So the linear model already does most of the work, and the hidden layer removes more than half of the remaining errors.

But look at what happens after epoch 20. The training loss keeps falling, by almost another factor of 9, while the test accuracy stays flat. The model keeps getting better at the images it has already seen, without getting any better at new ones. This is **overfitting**, and if we only looked at the training loss we would never notice it.

### What do the decision boundaries look like?

If you remember from the post on [Logistic regression](/blog/aimlj-5-logistic-regression), we projected the data onto its top-2 principal components and the decision boundary was a straight line. I wanted to see the same picture for this model, but now we have 10 classes, a hidden layer, and images which live in a 784-dimensional space (one dimension per pixel).

> How can we look at a boundary in 784 dimensions ?

We can take a flat 2-D *slice* of that space. Imagine cutting an orange with a knife and looking at the flat face: you don't see the whole orange, but what you see is really a part of it. Below is one such slice of our trained model, chosen so that it passes through the regions of all 10 digits:

<iframe src="/notebooks/plots/multiclass_slice.html" width="100%" height="500px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

Two things to notice:

- The **white lines are the decision boundaries**, and unlike in logistic regression, they bend.
- The **points are 1,000 test images flattened onto the slice**, and the crosses are the ones which the model misreads after flattening. There are a lot of them because flattening throws away most of the image, so don't read this as the accuracy of the model, which is still 97.5% on the full images.

> But the last layer is just softmax regression, so shouldn't the boundaries be straight ?

They are straight, but only locally, and the reason is ReLU. Every hidden neuron is either on or off, and the thin lines in the plot show where each of them switches. As long as we don't cross any of these lines, the same neurons stay on and the whole network is just a linear model with a straight boundary. When we do cross one, we get a slightly different linear model, and the boundary can change its direction. So a good way to think about our network is as many small linear models stitched together.

The idea of computing these boundaries exactly comes from a paper called [SplineCam](https://arxiv.org/abs/2302.12828) (Humayun et al., CVPR 2023), and the authors have also published a [library](https://github.com/AhmedImtiazPrio/splinecam) for it. How it works, and how to find a slice that shows all the digits, deserves a post of its own, so I will leave the math for later. If you are really curious and want to explore, please have a look at [this notebook](https://github.com/manavdahra/manavdahra.github.io/blob/main/notebooks/decision_boundary_slices.ipynb).

### Where does the model go wrong?

The final model misreads 252 out of the 10,000 test images. These are the 10 mistakes it was most confident about:

<iframe src="/notebooks/plots/multiclass_mistakes.html" width="100%" height="500px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

Some of these are hard to read even for us. Others, like the first 4 or the 8 in the second row, are quite clear, and the model still gets them wrong.

What I find more interesting is that in 108 of the 252 mistakes, the model was more than 90% confident in the wrong answer. Softmax always gives us numbers that look like probabilities, but that doesn't mean we can trust them as a measure of how sure we should be.

## Summary

- Softmax regression = one linear score per class + softmax, producing $K$ probabilities that sum to $1$. With $K = 2$ it becomes logistic regression.
- Cross-entropy loss is exactly the negative log-likelihood, so minimising it *is* maximum likelihood estimation.
- The gradient has the same *error times input* form as in linear and logistic regression.
- A hidden layer replaces the raw pixels with learned features, but the output layer and the loss stay the same.
- A ReLU network is many small linear models stitched together, which is why its decision boundaries can bend.
- On MNIST, a small network reaches ~97.5% test accuracy, and starts overfitting after about 20 epochs.

The full notebook with code and plots is available [here](https://github.com/manavdahra/manavdahra.github.io/blob/main/notebooks/multiclass_regression.ipynb).

> Why does a model get better at the training data without getting better at new data, and what can we do about it?

That is what the Bias-Variance tradeoff is about, and I will discuss it in the next post. Stay tuned!
