# Neural Splitting with Dice Roll

Grow a PyTorch network during training without changing the function it computes, then let the new copies learn apart. A best-of-n "dice roll" picks the starting weights while the network is still small.

The idea was prototyped in TensorFlow ([Splitting-Neurons](https://github.com/therealjjj77/Splitting-Neurons)). The write-up is [Machine Learning Granularity by Splitting Neurons](https://medium.com/analytics-vidhya/machine-learning-granularity-by-splitting-neurons-fd2f02e07817). This repository is the PyTorch implementation.

## Why start small and then grow

Training searches a loss surface with one axis per parameter. A bad random start is a basin you may never leave, and that risk grows as axes are added.

Picture an island in dense fog. You can teleport, but you can only see the slope under your feet, and you want the lowest point. Dividing the island into a few equal patches and sampling the center of each is cheap when the island is small. In a network the same idea means: start narrow, score several random initializations, train, then widen the network without throwing away the function it has already learned.

The identity underneath that last step is a dot product. Duplicate one entry of a vector and split the paired coefficient in half, and the product is unchanged. Check it in the spreadsheet ([xls](neural-network-granularity.xls), [ods](neural-network-granularity.ods)) or in the figure:

![Duplicating one vector entry and halving the paired coefficient leaves the dot product unchanged](matrix-dot-identity2.png)

## How a split preserves the output

A neuron with incoming weights \(w\), bias \(b\), activation \(f\), and outgoing weights \(w_{\text{out}}\) contributes

\[
h = f(w \cdot x + b), \qquad y = \cdots + w_{\text{out}}\, h + \cdots
\]

Replace it by \(n\) copies that share \(w\) and \(b\), and give each copy the outgoing weights \(w_{\text{out}} / n\). Every copy emits the same \(h\), and the next layer sees

\[
\sum_{j=1}^{n} \frac{w_{\text{out}}}{n}\, h = w_{\text{out}}\, h.
\]

Nothing else moves, so the whole network function is unchanged for any elementwise \(f\) (ReLU, sigmoid, linear, and so on). In exact arithmetic the two forwards match. In float32 they match to numerical noise.

`splits` is how many **extra** copies to add, so \(n = \text{splits} + 1\). Incoming weights are cloned. Every outgoing copy, including the original neuron, is divided by \(n\).

A pure clone leaves the two copies interchangeable, so gradient descent has no reason to make them different. The default split adds a small \(\varepsilon\) (`splitnn.DEFAULT_BIAS_NUDGE`, `1e-3`) to one copy's bias and subtracts the same \(\varepsilon\) from the other. The shifts sum to zero, so a linear unit is still exactly the same function. A nonlinearity stays close: away from a kink, \(f(z+\varepsilon)+f(z-\varepsilon)\) is \(2f(z)\), and near a kink the miss is on the order of \(\varepsilon\). Later updates can then pull the copies apart. The 2021 code multiplied only the new biases by `(1 + splits/1000)`, a one-sided bump that moves the function. Pass `bias_nudge=0` when you want an exact clone instead. With more than one extra copy the shifts alternate \(+\varepsilon, -\varepsilon\), and the last copy absorbs the remainder so the group still sums to zero.

Convolution channels are neurons too. Splitting one clones its filter and bias, clones a following batch-norm's scale, shift, and running stats for that channel, and divides the next layer's incoming weights. When the next layer is linear, those weights are the contiguous block of the flattened feature map that belongs to the channel (`torch.flatten` on NCHW). The block length is the feature-map size, not the kernel size.

Removing a neuron is separate and does **not** preserve the output. It drops that neuron's contribution.

## Which neurons are split

After `backward`, `accumulate_gradients` adds `|gradient|` into a dict keyed by parameter name. Signed gradients cancel across a step, so a neuron that is pushed up and then down looks idle. Magnitudes do not. Call it once per step, after `backward` and before `zero_grad`.

`gradients_average` then divides every stored tensor by the number of samples those steps covered. The original routine meant to do this and did not: the division was written into a loop variable and thrown away. The split decision itself only compares a neuron with its layer mean, so the scale does not change who is picked. The stored values are still the per-sample magnitudes.

A neuron's score is its **bias** gradient (one number per output). Layers without a bias use the mean absolute weight gradient of that output instead. Let \(\mu\) be the mean score in the layer.

- **Split** when the score is above \(\mu (1 + \text{cutoffadd})\). Raise `cutoffadd` to split fewer neurons. The magnitudes in a trained layer are roughly log-normal, so the mean sits near the peak and the tail past it is the set still moving.
- **Remove** when `0 < cutoffrem < 1` and the score is below \(\mu (1 - \text{cutoffrem})\). `cutoffrem` of `0` or at least `1` turns removal off. A negative `cutoffrem` instead removes neurons whose bias is below that value. That second rule was experimental and did not help in the original trials.
- The last linear or convolution layer is the output head and is never split.
- If the model already has more than `max_params` parameters, the call does nothing. One call can still overshoot that budget, because the check happens once and then every neuron that qualifies is split.

Run this between epochs, not in the middle of a batch, so a neuron is not scored on the unsettled step right after it was created.

## Dice roll

`roll_dice` draws `rolls` fresh initializations (`reset_parameters` on every module that has it) and scores each one on the same `batches` minibatches, in eval mode, with no optimizer step. The initialization with the lowest loss is loaded back into the model.

Scoring is one batched forward via `torch.func.vmap` when the model allows it, and a plain loop over candidates otherwise. Caching one slice of data means a lucky shuffle cannot crown a different winner. While the network is narrow this search is cheap, which is the reason to start small.

The 2021 routine never actually kept the winner: `layer2 = layer` only rebound a loop variable, so training started from the last draw. It also walked the loader again for every roll, so each draw saw different rows.

## Install

Python 3.10+ and PyTorch 2.2 or newer. CPU and CUDA are the same code. Tensors follow the parameter device.

```bash
pip install -e .
# MNIST / CIFAR example
pip install -e ".[examples]"
# tests
pip install -e ".[dev]"
pytest
```

`requirements.txt` lists the same runtime and test dependencies.

## Usage

Register linear and convolution layers in forward order. Keep the forward pass dynamic: `torch.flatten`, not a view that bakes in today's width. A hard-coded `view` breaks on the next split.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import splitnn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loader_kw = splitnn.loader_kwargs(device)  # workers, pin_memory
pin = loader_kw["pin_memory"]

# inputs, targets = ...
loader = DataLoader(TensorDataset(inputs, targets), batch_size=32, shuffle=True, **loader_kw)

model = Net().to(device)  # layers registered in forward order
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

splitnn.roll_dice(model, criterion, loader, batches=2, rolls=8, device=device)

for epoch in range(epochs):
    accumulated = {}
    seen = 0
    for x, y in loader:
        x = x.to(device, non_blocking=pin)
        y = y.to(device, non_blocking=pin)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        splitnn.accumulate_gradients(model, accumulated)
        optimizer.step()
        seen += y.size(0)
    splitnn.gradients_average(accumulated, seen)
    optimizer = splitnn.split_neurons(
        model,
        accumulated,
        optimizer,
        splits=1,        # one extra copy of each selected neuron
        cutoffadd=0.5,   # higher: fewer splits
        cutoffrem=1.0,   # 1.0 disables removal
        max_params=12_000_000,
        # bias_nudge defaults to +1e-3 on one copy and -1e-3 on the other.
        # Pass 0 for an exact clone.
        verbose=1,
    )
```

`split_neurons` returns the same optimizer. Its Adam or SGD moments are index-mapped onto the new parameter shapes, so the next `step` works without building a new optimizer. Moments are copied with their neurons. They are not rescaled when outgoing weights are divided.

`torch.save(model, path)` keeps the grown shapes. A `state_dict` will not load into a module that was constructed at the old width. `splitnn.layer_sizes(model)` reports `(fan_in, fan_out)` for each linear and convolution layer.

Scripts:

- `python examples/synthetic_smoke.py` — a few dozen steps on random 8×8 images. Checks that a split leaves outputs unchanged, then trains another epoch on the grown net. This is the short run used to verify the package.
- `python examples/image_classifier.py --dataset mnist --epochs 1 --max-steps 30` — MNIST or `--dataset cifar10`. Same device path, pinned memory and non-blocking copies on CUDA, worker processes when you ask for them.

On CUDA, `loader_kwargs` pins host memory and defaults to a few workers. Pass `non_blocking=True` on `.to(device)` so the copy can overlap. On CPU the default is zero workers; both examples accept an explicit worker count, and the smoke script uses two.

## Results

These numbers are the original CIFAR-10 trials stored under [`Research/`](Research/README.md). They were not re-run on the modernized code.

**Limited time** (7 minutes, 10 runs). The test networks started narrow (300, then 25, then 15 channels), rolled the dice, and split after each epoch. Each control started already at the width that test run finished with, and did not roll or split.

- Accuracy about **11.93%** higher on average
- Loss about **17.86%** lower on average

Every test run beat its control. At 100 rolls the search itself spent over a minute of the budget, so later runs used 30. Write-up and table: [`Research/Limited Time Trial`](Research/Limited%20Time%20Trial/README.md).

**Unlimited time** (train until validation accuracy peaks, then keep going for twice that long; 10 runs).

- Accuracy about **4.79%** higher
- Loss about **12.01%** lower
- Best result in about **47.25%** less time

Write-up and table: [`Research/Unlimited Time Trial`](Research/Unlimited%20Time%20Trial/README.md).

The unlimited-time notes are also where accumulation switched from signed gradients to magnitudes. Signed values cancelled, the histogram was not the log-normal the cutoff assumes, and the first layer split far more often than the later ones. Magnitudes fixed that, and the cutoff moved to "mean times `(1 + cutoffadd)`".

## Limits

- Layers are paired in the order they were registered. That order has to be the order of `forward`.
- `Conv1d` and `Conv2d` with `groups != 1` cannot be the layer that *receives* a split. `LayerNorm` between splittable layers is rejected. The old file had an unfinished GRU splitter; `split_neurons` never called it, and it is not in this package.
- The forward pass has to follow the grown widths.
- Neuron removal changes the function. A pure split does not.
- `max_params` is checked once per call.
- Dice roll wants a `vmap`-friendly `forward`. Ordinary `nn` layers are. If `vmap` refuses the model, candidates are scored one at a time.

## Layout

- `splitnn/` — the library
- `examples/synthetic_smoke.py` — short end-to-end run
- `examples/image_classifier.py` — MNIST or CIFAR-10
- `tests/` — output preservation, and training through a split
- `Research/` — the original trials, left as they were
- `Deprecated/` — the 2021 sources, including `splitnn-v1.04.py`
- `neural-network-granularity.xls` — the spreadsheet check of the identity

## License

GPL-2.0-only. There is no warranty. See [LICENSE](LICENSE).
