<!-- Draft, not listed in app.py yet. Moved here from the post on hidden neurons.
Code and plots: the last sections of notebooks/hidden_neurons.ipynb -->

## Convolutional neural networks

What if we learn a small detector once, and use it everywhere? This is the idea of a **convolution**. Instead of 784 weights, a filter $w$ has only $5 \times 5 = 25$, and we slide it over the whole image:

$$
h_{r,c} = \text{ReLU}\left( \sum_{i=-2}^{2} \sum_{j=-2}^{2} w_{i,j} \, x_{r+i, c+j} + b \right)
$$

It is the same *multiply and add* as before, but on a small patch around the pixel in row $r$ and column $c$. The output is not a single number but a new image, called a **feature map**, which shows where the filter found its pattern. If the digit moves, the feature map moves with it.

Sharing the weights also makes the layer much smaller. 16 of these filters have $16 \cdot (25 + 1) = 416$ parameters, compared to 50,240 in our first layer. Here is a small CNN with two such layers:

```python
class ConvClassifier(Module):

    def __init__(self):
        super().__init__()
        self.conv1 = Conv2d(1, 16, kernel_size=5, padding=2)
        self.conv2 = Conv2d(16, 32, kernel_size=5, padding=2)
        self.pool = MaxPool2d(2)
        self.relu = ReLU()
        self.linear = Linear(32 * 7 * 7, 10)

    def forward(self, x: t.Tensor) -> t.Tensor:
        x = x.reshape(-1, 1, 28, 28)              # back to an image
        x = self.pool(self.relu(self.conv1(x)))   # (16, 14, 14)
        x = self.pool(self.relu(self.conv2(x)))   # (32, 7, 7)
        return self.linear(x.flatten(start_dim=1))
```

Two things are new here:

- **Pooling** keeps only the largest value of every $2 \times 2$ block. The maps get smaller, and the exact position of a stroke matters a bit less.
- **The second layer looks at the maps of the first one**, so it can combine small strokes into bigger shapes, like a corner or a curve.

The last layer is softmax regression again, and the loss and the training loop don't change.

### Does it work?

After 10 epochs (with the default weight decay), the CNN reads **99.1%** of the test images correctly. It makes 90 mistakes instead of 229, with 28,938 parameters instead of 50,890. And this is what happens when we move the digits:

<iframe src="/notebooks/plots/neurons_shift.html" width="100%" height="420px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

With a shift of 3 pixels the CNN still reads 89% of the digits. It is not immune to shifts, because its last layer still has a separate weight for every place in the $7 \times 7$ maps, but it is much more robust.

And our 7? The CNN reads it as a **7**, with 99.5% confidence.

### Can we open up the CNN too?

We can draw the filters of its first layer in the same way. The top row shows 6 of the 16 filters, and the bottom row shows where each of them responds in our 7:

<iframe src="/notebooks/plots/neurons_feature_maps.html" width="100%" height="330px" frameborder="0" style="border: none; border-radius: 8px; overflow: hidden;" scrolling="no"></iframe>

Each filter now finds its pattern everywhere in the image. Filter 5, for example, lights up along the horizontal strokes, both at the top of the 7 and at the bar near its foot.

But we also lost something. A $5 \times 5$ filter sees only a tiny part of a stroke, so it tells us much less than the images of our first model. The interesting shapes are now in the second layer, whose inputs are feature maps and not pixels, so we can't simply draw its weights any more. The better model is harder to explain.

