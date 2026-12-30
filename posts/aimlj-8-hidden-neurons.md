## A confident mistake

<a href="/aiml/hidden-neurons/overview.png" target="_blank"><img src="/aiml/hidden-neurons/overview.png" alt="A handwritten 7 with a horizontal bar near its foot, the weights of neuron 3, the two multiplied together, and a bar chart of how much each neuron favours 0 over 7" style="width:100%;border-radius:8px;"></a>

The digit on the left is a **7**. The model in this post is 97% sure that it is a **0**, and the rest of the figure shows why. Don't worry if it doesn't make sense yet, we will go through each part.

In the post on [Multi-class classification](/blog/aimlj-7-multiclass-classification), I trained a small neural network to read handwritten digits. It has one hidden layer with 64 neurons, and it gets about 97.5% of the test images right. But we treated the hidden layer as a black box. In this post we will open it up, and trace this mistake back to the neurons that caused it.

What we find will also show us what this kind of network can't do.

> I did promise to talk about the Bias-Variance tradeoff next. It is still coming, and we will meet a part of it on the way.

As a reminder, this is our model:

$$
h = \text{ReLU}(W_1 x + b_1), \qquad z = W_2 h + b_2
$$

<a href="/aiml/hidden-neurons/model.svg" target="_blank"><img src="/aiml/hidden-neurons/model.svg" alt="The model: a 28 by 28 image is flattened into 784 pixels x, the weights W1 connect them to 64 hidden neurons h with ReLU, the weights W2 connect those to 10 scores z, and softmax turns the scores into probabilities. The connections of neuron 3 are highlighted." style="width:100%;border-radius:8px;"></a>

The small $1$ and $2$ only tell us which layer the weights belong to:

- $x$ holds the 784 pixels of the image.
- $W_1$ holds the weights of the **first layer**, from the pixels to the hidden neurons. It has 64 rows and 784 columns, so each row holds the weights of one neuron. $b_1$ holds the 64 biases.
- $h$ holds the outputs of the 64 hidden neurons.
- $W_2$ holds the weights of the **second layer**, from the hidden neurons to the scores. It has 10 rows and 64 columns, so each column tells us how one neuron changes the score of every digit. $b_2$ holds the 10 biases.
- $z$ holds the 10 scores, one for each digit from 0 to 9. Softmax turns them into probabilities.

The yellow lines in the diagram show everything that belongs to a single neuron: its 784 weights in $W_1$ on the left, and its 10 weights in $W_2$ on the right. In the rest of the post we will look at exactly these two sets of weights.

A **neuron** (also called a *unit*) computes one entry of $h$: it multiplies every pixel by a weight, adds everything up with a bias, and applies ReLU. So each neuron looks at the whole image and answers with a single number, which tells us how strongly it found its pattern.

## Drawing the weights

Each hidden neuron has 784 input weights, and each weight multiplies one particular pixel. So we can put every weight back at the position of its pixel, and get a $28 \times 28$ image. Ink on the yellow pixels excites the neuron, and ink on the blue pixels suppresses it.

I drew the first 8 neurons of our model, and there was not much to see. They are the top row of this plot:

<iframe src="/notebooks/plots/neurons_weight_decay.html" width="100%" height="330px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

There are some strokes, but they are buried in noise. This noise is simply what is left of the random starting weights, because almost nothing in our training removes it.

We can fix that with **weight decay**: at every step, the optimizer also shrinks all the weights a little, so only the ones that the data keeps pushing back up can stay large. I trained the same model again, from the same starting weights and with the same batches, but with a weight decay of $1.0$ instead of PyTorch's default of $0.01$. That is the bottom row, and now we can see what the neurons are looking for.

It is not only about nicer pictures:

| | Weight decay 0.01 | Weight decay 1.0 |
|---|---|---|
| Accuracy on training images | 99.96% | 98.77% |
| Accuracy on test images | 97.48% | 97.71% |
| Mistakes on test images | 252 | 229 |
| Mistakes with more than 90% confidence | 108 | 16 |

The first model gets almost every training image right, yet it is no better on images it has never seen. This is **overfitting**. It is also overconfident: in 108 of its 252 mistakes, it was more than 90% sure of the wrong answer. Large weights give large scores, and large scores push the softmax towards $0$ and $1$.

> The gain in test accuracy is tiny. I repeated the comparison with 5 other random seeds, and the average went from 97.5% to 97.7%. The real gains are in the last row and in the pictures.

From here on, we will use the second model. It is the one that reads our 7 as a 0. The first one was also wrong, it read a 5.

## What is each neuron looking for?

Here are all the 64 neurons:

<iframe src="/notebooks/plots/neurons_weights.html" width="100%" height="800px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

The label `3 → 0` means that neuron 3 pushes most for the digit 0 (we will see how to compute this in a moment). Three things to notice:

- Many neurons look like **stroke detectors**: a yellow streak next to a blue one, at a certain place and angle. The neuron gets excited by a stroke on the yellow streak, but if the stroke is slightly shifted it lands on the blue one, and the neuron stays quiet.
- None of them looks like a complete digit. The model recognises a digit by combining many small pieces of evidence, and more than half of the neurons are on for an average image.
- Neuron 62 is blank. It is never on, for any training or test image. This is called a **dead neuron**: when ReLU outputs $0$ its gradient is also $0$, so training can't bring it back, and weight decay has shrunk its weights to almost nothing.

## Which digits does each neuron push for?

The answer is in the output weights $W_2$, which has one weight for every pair of neuron and digit. Softmax only cares about the differences between the scores, so for each neuron we subtract its average over the 10 digits. If the result is positive the neuron is evidence *for* that digit, and if it is negative it is evidence *against* it.

> But how do we know that the neurons really do what their weights suggest ?

We can switch a neuron off by setting its output to $0$, and measure the accuracy on each digit again. This is called **ablation**. If a neuron really supports a digit, then that digit should suffer without it:

<iframe src="/notebooks/plots/neurons_ablation.html" width="100%" height="500px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

The yellow staircase at the top comes from sorting the neurons by the digit they push most for. There is a fainter blue staircase in the same place at the bottom, so those digits do suffer. For 26 of the 63 living neurons, the digit that suffers most is exactly the one the neuron pushes most for. By pure chance we would expect about 6.

But the damage is small. Even without neuron 46, which matters the most, the model loses less than 1 point of accuracy. The evidence is spread over many neurons, so when one is missing the others cover for it.

## Why was the 7 read as a 0?

Now let's go back to our **7**. The scores are just sums over the hidden neurons, so we can split the gap between the score of the 0 and the score of the 7 exactly:

$$
z_0 - z_7 = \sum_{u=0}^{63} h_u \left( W_{2,0u} - W_{2,7u} \right) + (b_{2,0} - b_{2,7})
$$

Here is what each term means:

- $z_0$ and $z_7$ are the scores of the digits 0 and 7. If the difference is positive, the model prefers the 0.
- $u$ goes over the 64 hidden neurons, counted from 0 like in the plots.
- $h_u$ is the output of neuron $u$ for this image. It is $0$ if the neuron is off.
- $W_{2,0u}$ is the weight from neuron $u$ to the score of the 0, and $W_{2,7u}$ is its weight to the score of the 7. If the first one is larger, the neuron favours the 0.
- $b_{2,0}$ and $b_{2,7}$ are the biases of the two scores. They don't belong to any neuron, and their difference is only 0.02 here.

So each term in the sum tells us how much one neuron contributed to the wrong answer. The bars below show the largest ones, and the images above them show what excited the most guilty neuron:

<iframe src="/notebooks/plots/neurons_trace.html" width="100%" height="500px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

Neuron 3 did most of the damage. Its output is 12.6, and its weight to the 0 is larger than its weight to the 7 by 0.23, so it favours the 0 by $12.6 \times 0.23 \approx 2.9$. The total gap is 4.0.

Its weights tell us why. Neuron 3 has a yellow strip along the bottom of the image. A 0 has ink there, because its curve closes at the bottom, while a 7 usually ends in a thin stroke and covers only a small part of the strip. But this 7 has a horizontal bar near its foot, and it lands right on the strip. This is why its output is so high: an average 7 gives only 2.5, and an average 0 gives 7.3.

### Compare it with a 7 that the model gets right

The very first test image is also a 7, and the model reads it correctly with 99.9% confidence. Here is the same neuron, and the same comparison between the 0 and the 7:

<iframe src="/notebooks/plots/neurons_trace_correct.html" width="100%" height="500px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

This 7 ends in a thin stroke, so it only crosses the yellow strip instead of lying along it. Some of its ink also lands on the blue weights, which pulls the output of neuron 3 down to 2.5. The neuron still favours the 0 a little, by 0.6, but now most of the bars point down: the other neurons easily outvote it, and the 7 wins by 9.3.

> So can we fix the model by removing neuron 3 ?

No. Without it, the 7 with the bar is still read as a 0, although with 72% confidence instead of 97%, and we have to remove neuron 21 as well before the answer becomes a 7. And out of the 24 digits that were wrongly read as a 0, removing neuron 3 fixes only 2.

The neuron isn't broken. It looks for ink at the bottom of the image, and it found some. The problem is that this is *all* it can do. It doesn't know whether the ink belongs to a curve or to a bar, and it only looks in one place.

## The detectors are stuck in one place

That last point is easy to test. Every weight belongs to one pixel, so what happens if we move the digits by a few pixels? For us nothing changes, a 7 is still a 7. For the model, the accuracy drops from 97.7% to **57%** after a shift of only 3 pixels (counting only the digits that are still complete after the shift).

> Didn't we learn anything about digits then ?

We did, but only about digits in the middle of the image. A stroke that moves by 3 pixels needs a different neuron, and the model has never seen it there. It would have to learn the same stroke again and again, once for every position. That is a waste of weights and of training data.

## Summary

- In the first layer every weight belongs to a pixel, so we can draw the hidden neurons as images. Weight decay removes the noise and leaves the strokes.
- The weights only suggest what a neuron does. Ablation tests it.
- The scores are sums over the hidden neurons, so a mistake can be split exactly into what each neuron contributed.
- A fully connected layer has to learn a stroke separately at every position, so it breaks when the digits move by a few pixels.

The full notebook with code and plots is available [here](https://github.com/manavdahra/manavdahra.github.io/blob/main/notebooks/hidden_neurons.ipynb).

If you enjoyed opening up a model, I did the same with a tiny transformer in [How does a tiny transformer list permutations?](/blog/aimlj-9-permutation-circuit).

## Coming next: detectors that can move

> What if we learn a small detector once, and slide it over the whole image ?

This is the idea behind **convolutional neural networks** (CNNs). Here is a first look inside one. The top row shows 6 of its detectors, called *filters*, and each of them is only $5 \times 5$ pixels. The bottom row shows where each filter found its pattern in our 7:

<iframe src="/notebooks/plots/neurons_feature_maps.html" width="100%" height="330px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

Look at filter 5: it lights up along the top of the 7, and also along the bar near its foot. One small detector finds horizontal strokes in both places, while our neuron 3 could only look at the bottom.

This network reads our 7 correctly, with 99.5% confidence, and it needs *fewer* parameters than the one we just opened up. How that is possible deserves a post of its own. Stay tuned!
