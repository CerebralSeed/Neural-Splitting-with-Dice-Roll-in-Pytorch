# Neural Splitting with Dice Roll

Grow a PyTorch network during training without changing the function it computes, then let the new copies learn apart. A best-of-n "dice roll" picks the starting weights while the network is still small.

The idea was prototyped in TensorFlow ([Splitting-Neurons](https://github.com/therealjjj77/Splitting-Neurons)). The write-up is [Machine Learning Granularity by Splitting Neurons](https://medium.com/analytics-vidhya/machine-learning-granularity-by-splitting-neurons-fd2f02e07817). This repository is the PyTorch implementation.

## Why start small and then grow

Training searches a loss surface with one axis per parameter. A bad random start is a basin you may never leave, and that risk grows as axes are added.

Picture an island in dense fog. You can teleport, but you can only see the slope under your feet, and you want the lowest point. Dividing the island into a few equal patches and sampling the center of each is cheap when the island is small. In a network the same idea means: start narrow, score several random initializations, train, then widen the network without throwing away the function it has already learned.

The identity underneath that last step is a dot product. Duplicate one entry of a vector and split the paired coefficient in half, and the product is unchanged. Check it in the spreadsheet ([xls](neural-network-granularity.xls), [ods](neural-network-granularity.ods)) or in the figure:

![Duplicating one vector entry and halving the paired coefficient leaves the dot product unchanged](matrix-dot-identity2.png)

## How a split preserves the output

A neuron with incoming weights $w$, bias $b$, activation $f$, and outgoing weights $w_{\text{out}}$ contributes

$$
h = f(w \cdot x + b), \qquad y = \cdots + w_{\text{out}}\, h + \cdots
$$

Replace it by $n$ copies that share $w$ and $b$, and give each copy the outgoing weights $w_{\text{out}} / n$. Every copy emits the same $h$, and the next layer sees

$$
\sum_{j=1}^{n} \frac{w_{\text{out}}}{n}\, h = w_{\text{out}}\, h.
$$

Nothing else moves, so the whole network function is unchanged for any elementwise $f$ (ReLU, sigmoid, linear, and so on). In exact arithmetic the two forwards match. In float32 they match to numerical noise.

`splits` is how many **extra** copies to add, so $n = \text{splits} + 1$. Incoming weights are cloned. Every outgoing copy, including the original neuron, is divided by $n$.

A pure clone leaves the two copies interchangeable, so gradient descent has no reason to make them different. The default split adds a small $\varepsilon$ (`splitnn.DEFAULT_BIAS_NUDGE`, `1e-3`) to one copy's bias and subtracts the same $\varepsilon$ from the other. The shifts sum to zero, so a linear unit is still exactly the same function. A nonlinearity stays close: away from a kink, $f(z+\varepsilon)+f(z-\varepsilon)$ is $2f(z)$, and near a kink the miss is on the order of $\varepsilon$. Later updates can then pull the copies apart. The 2021 code multiplied only the new biases by `(1 + splits/1000)`, a one-sided bump that moves the function. Pass `bias_nudge=0` when you want an exact clone instead. With more than one extra copy the shifts alternate $+\varepsilon, -\varepsilon$, and the last copy absorbs the remainder so the group still sums to zero.

Convolution channels are neurons too. Splitting one clones its filter and bias, clones a following batch-norm's scale, shift, and running stats for that channel, and divides the next layer's incoming weights. When the next layer is linear, those weights are the contiguous block of the flattened feature map that belongs to the channel (`torch.flatten` on NCHW). The block length is the feature-map size, not the kernel size.

Removing a neuron is separate and does **not** preserve the output. It drops that neuron's contribution.

## Which neurons are split

After `backward`, `accumulate_gradients` adds `|gradient|` into a dict keyed by parameter name. Signed gradients cancel across a step, so a neuron that is pushed up and then down looks idle. Magnitudes do not. Call it once per step, after `backward` and before `zero_grad`.

`gradients_average` then divides every stored tensor by the number of samples those steps covered. The original routine meant to do this and did not: the division was written into a loop variable and thrown away. The split decision itself only compares a neuron with its layer mean, so the scale does not change who is picked. The stored values are still the per-sample magnitudes.

A neuron's score is its **bias** gradient (one number per output). Layers without a bias use the mean absolute weight gradient of that output instead. Let $\mu$ be the mean score in the layer.

- **Split** when the score is above $\mu (1 + \text{cutoffadd})$. Raise `cutoffadd` to split fewer neurons. The magnitudes in a trained layer are roughly log-normal, so the mean sits near the peak and the tail past it is the set still moving.
- **Remove**, optionally, before the split. `cutoffrem` of `0` or at least `1` (the default is `1`) deletes nothing. A value strictly between those is the fraction of the deadest neurons to delete, scored from activations, and that deletion finishes before any neuron is split. It needs an `ActivationTracker`. See [Deleting dead neurons](#deleting-dead-neurons).
- The last linear or convolution layer is the output head and is never split.
- If the model already has more than `max_params` parameters, the call does nothing. One call can still overshoot that budget, because the check happens once and then every neuron that qualifies is split.

Run this between epochs, not in the middle of a batch, so a neuron is not scored on the unsettled step right after it was created.

## Dice roll

`roll_dice` draws `rolls` fresh initializations (`reset_parameters` on every module that has it) and scores each one on the same `batches` minibatches, in eval mode, with no optimizer step. The initialization with the lowest loss is loaded back into the model.

Each roll resets the same module, scores the cached batches one at a time, and keeps a copy of the weights only when that roll is the best so far. Two copies of the parameters are in memory: the module being scored, and the winner. Caching one slice of data means a lucky shuffle cannot crown a different winner. While the network is narrow this search is cheap, which is the reason to start small.

The 2021 routine never actually kept the winner: `layer2 = layer` only rebound a loop variable, so training started from the last draw. It also walked the loader again for every roll, so each draw saw different rows.

## Why the dice roll: avoiding bad initializations

Some random initializations train poorly, and the bad ones often show up before a long run. [Dodge et al. 2020, Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping](https://arxiv.org/abs/2002.06305) found that unlucky seeds are consistent, are detectable early, and that stopping them early saves compute. [Picard 2021, torch.manual_seed(3407) is all you need](https://arxiv.org/abs/2109.08203) measured large seed-to-seed variance on CIFAR-10, including outlier seeds. [Lu et al. 2019, Dying ReLU and Initialization](https://arxiv.org/abs/1903.06733) describes a sharper failure: a deep ReLU network can be born dead at initialization and then never train.

The scale of the draw is part of the cause. [He et al. 2015, Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) and [Glorot & Bengio 2010](https://proceedings.mlr.press/v9/glorot10a.html) showed that the variance of the initial weights decides whether a deep net trains. [Frankle & Carbin 2019, The Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635) makes the matching point about which weights: specific initial values matter, not just the architecture.

`roll_dice` screens the small starting network before any real training. It draws `rolls` candidate initializations (`reset_parameters` on every module that has it), scores each on the same few cached minibatches, and loads the lowest loss back into the model. Scoring is a no-grad forward in eval mode, with no optimizer step. A non-finite score is discarded, and if every roll is non-finite the call raises instead of starting training. Screening many initializations is cheap because the network is still narrow. Splitting then grows that network without changing the function it computes, so training continues from a start that already scored well. A secondary benefit of splitting: a stuck run is visible within the first epoch or two, while the network is still small and a failed start is cheap to abandon.

### Results (CIFAR-10, 10 runs per arm)

Updated study is in! Timed and untimed, finished on 12/10/2026. Ten runs per arm from `examples/cifar10_limited_trial.py`. The numbers under [Results](#results) are the original 2021 trials. `dice_split` rolls the dice, then splits. `split` starts at the same small width and only splits. For each seed, `control` is that seed's finished `dice_split` width and parameter count, trained from scratch with no roll and no split. Entries are mean ± sample SD.

**Timed.** Each run trains for 7 minutes of wall time. The accuracy is the final test accuracy.

| Arm | Final test accuracy | Mean epochs |
| --- | ---: | ---: |
| dice_split | 72.92% ± 0.58 | 11.7 |
| split | 73.39% ± 0.69 | 11.5 |
| control | 51.45% ± 16.10 | 7.7 |

Control run i=1 stayed at 10%, chance level. With that run left out, the control is n=9, mean 56.05%, SD 7.28, 95% CI 50.46–61.64, median 56.14%. Against all 10 control runs, `dice_split` is about +21.5 points and `split` about +21.9, both p≈0.002, d≈1.9. Against the nine-run control: `dice_split` +16.87 (p=1.1e-4, d=3.37), `split` +17.34 (p=9e-5, d=3.46). Mann-Whitney p≈0.0003 with the stuck run included and with it left out. `dice_split` minus `split` is −0.47 accuracy points (p=0.12). `split` had the lower loss (p=0.02).

**Untimed.** Each run trains until its test accuracy peaks, then for twice as many epochs as it took to reach that peak, with a cap of 100 epochs. The runs finished on 10 December 2026 at 12:10 PM UTC+7, with no errors. Peak test accuracy is the headline number.

| Arm | Peak test accuracy | 95% CI | Total minutes | Minutes to peak | Mean epochs |
| --- | --- | --- | ---: | ---: | ---: |
| dice_split | 73.90% ± 0.29 | 73.69–74.10 | 38.9 ± 20.3 | 10.8 ± 7.3 | 49.0 |
| split | 74.03% ± 0.46 | 73.69–74.36 | 31.8 ± 14.2 | 8.6 ± 4.9 | 41.7 |
| control | 62.62% ± 5.68 | 58.56–66.69 | 71.0 ± 16.4 | 26.0 ± 8.6 | 82.9 |

`dice_split` versus control: accuracy +11.28 points (p=0.00014, d=2.80), total time −32.1 min (p=0.0011, d=−1.74), time to peak −15.2 min (p=0.0005, d=−1.91). `split` versus control: accuracy +11.40 points (p=0.00013, d=2.83), total time −39.2 min (p=0.00002, d=−2.55), time to peak −17.5 min (p=0.00006, d=−2.51). `dice_split` versus `split`: accuracy −0.13 points (p=0.47, d=−0.33), with no significant difference in time. Control peaks ranged from 50.4% to 68.2%. The splitting arms ranged from 73.3% to 74.9%. The 100-epoch cap was hit by `dice_split` run i=2 and by control runs i=0, 3, 6, and 8. After the peak, both splitting arms overfit: test loss rises from about 0.8 at its lowest to between 2 and 9 at the end, and final accuracy is 1–3 points below the peak. Control overfits less, and its peak is lower.

**Failed runs.** In the timed study, 0 of 20 runs in the two splitting arms failed, and 1 of 10 control runs did. In the untimed study, no run in any arm failed. A Fisher exact test on 0/20 versus 1/10 gives p≈0.33, so the counts by themselves are an observation and are not a significant difference. Splitting makes a problematic run visible in the first epoch or two, while the network is still small. The dice roll is there so training starts from an initialization that already scored as trainable.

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
        cutoffrem=1.0,   # 1.0 leaves removal off. 0.1 deletes the deadest 10% first.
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
- `python examples/transformer_ffn.py` — a tiny transformer language model. Splits feed-forward neurons, checks the logits, saves the grown module, and trains a few more steps.

## Taking a run live

This is the path from a small trainable net to a checkpoint you can load for inference.

1. Install the package into the environment that will train (`pip install -e .`). Use one device for the whole run: `cuda` if you have it, otherwise `cpu`. `loader_kwargs` turns on pinned memory and workers only for CUDA. Move each batch with `non_blocking=True` when `pin_memory` is set.
2. Build the model small. Register linear and convolution layers in forward order, and flatten with `torch.flatten` so a later split can change the width. Roll the dice on a few batches before the first epoch (`roll_dice`). That search is only cheap while the net is narrow.
3. Train one epoch. After each `backward`, and before `zero_grad`, call `accumulate_gradients`. At the end of the epoch call `gradients_average` with the number of samples you actually saw.
4. Call `split_neurons` (or `split_ffn_neurons` for a transformer) and keep the optimizer it returns. The next epoch's `step` uses the grown parameters and the copied Adam or SGD moments. Do this between epochs, not mid-batch.
5. Watch the printed widths. If nothing grows, lower `cutoffadd`. If it grows too fast, raise it. Leave `cutoffrem` at `1` until you have a reason to delete neurons. A value between `0` and `1` deletes that fraction of the deadest neurons before the split, and it needs an `ActivationTracker`. Deleting changes the function. The default `±1e-3` bias nudge does not, beyond a small nonlinearity error.
6. Save the module itself, not a `state_dict` aimed at the original class:

```python
torch.save(model, "grown.pt")
model = torch.load("grown.pt", weights_only=False, map_location="cpu")
model.eval()
```

The loaded object already has the grown `Linear` and `Conv` modules. `layer_sizes(model)` tells you the widths if you would rather rebuild the class by hand and then `load_state_dict`. From there, inference is an ordinary `eval` forward. Keep training by building the optimizer on `model.parameters()` after the load. Moments are not stored in the module, so a fresh optimizer starts with empty Adam statistics. Split again later the same way.

## Transformers

Feed-forward hidden units are the neurons. In a pre-norm block

$$
y = x + W_{\text{down}}\, f(W_{\text{up}} x + b)
$$

cloning one row of $W_{\text{up}}$ and $b$, and dividing the matching column of $W_{\text{down}}$ by the number of copies, leaves $y$ unchanged. Attention, layer-norm, and the embedding stay at `d_model`.

```python
optimizer = splitnn.split_ffn_neurons(
    model,
    accumulated,
    optimizer,
    splits=1,
    cutoffadd=0.5,
    cutoffrem=1.0,
    verbose=1,
)
```

`nn.TransformerEncoderLayer` is picked up automatically (`linear1` / `linear2`), as are `fc1`/`fc2`, `up_proj`/`down_proj`, `c_fc`/`c_proj`, and `wi`/`wo` when those attributes are `nn.Linear`. Other names go in `pair_names=(("up", "down"),)`. GPT-2's fused `Conv1D`, whose weight is stored transposed, is not an `nn.Linear` and is not split by this function.

This is the per-neuron version of the loss-preserving width growth in Shen, Walsh, Keutzer, Dodge, Peters, and Beltagy, [Staged Training for Transformer Language Models](https://arxiv.org/abs/2203.06211) (arXiv:2203.06211). Their operator doubles the residual stream of an entire GPT-2, including embeddings and attention, and divides the logit projection by two so the loss is unchanged. They also copy Adam moments, for the same reason this library remaps optimizer state: otherwise the steps right after growth are spent re-estimating them. `split_ffn_neurons` does not double `d_model`. Running `split_neurons` on a transformer would, and the residual add would stop matching. Use `split_ffn_neurons` instead.

## Doubling one attention head

`nn.MultiheadAttention` uses one width for the residual stream, the stacked heads, and the output, so adding a head there widens the whole layer. `MultiHeadAttention` keeps `d_model` fixed. Head $h$ contributes

$$
y_h = W_{\text{out},h}\, \mathrm{softmax}(Q_h K_h^\top / \sqrt{d})\, V_h
$$

and the block adds $\sum_h y_h$. Cloning $Q_h$, $K_h$, and $V_h$, and giving each copy half of $W_{\text{out},h}$, leaves that sum unchanged. The same input still produces the same output. Layer-norm and the feed-forward block stay as they are.

Which head to double is a loss recorded per head, not one number for the whole attention module. The forward keeps each head's attention output. After `backward`, $|\partial L/\partial h|$ is summed over the batch, the sequence, and the head channels into that head's own slot, and those slots are added across steps. A head is doubled when its total is above $\mu (1 + \text{cutoffadd})$.

```python
splitnn.adopt_multihead_attention(model)  # stock MultiheadAttention -> MultiHeadAttention
# inside the training step, after loss.backward():
splitnn.accumulate_head_losses(model, head_losses)
# between epochs:
optimizer = splitnn.split_attention_heads(
    model, head_losses, optimizer, splits=1, cutoffadd=0.0, verbose=1,
)
```

`cutoffadd=0` doubles every head strictly above the mean of its layer. `bias_nudge` defaults to `0`, an exact clone. A nonzero nudge is applied only to the value bias, `+eps` on one copy and `-eps` on the other. Query and key biases stay exact, because a shift there would change the softmax. A value-bias shift cancels, because each attention row sums to one.

`python examples/double_head.py` trains four steps, prints the four head losses, doubles the heads above the mean, and checks the output. On CPU that run went from 4 heads to 6, left `d_model` at 32, and moved the output by about `2e-7`.

## Skip connections

`split_neurons` pairs layers in registration order. A skip breaks that: the tensor added back to an earlier activation has to keep the original width. `split_graph` traces the forward pass and splits a neuron only when every use of its activation is a later convolution or linear (plus channel-wise ops such as batch-norm and ReLU). An add, a concatenation, or the model output locks that width, so the residual branch stays put.

```python
optimizer = splitnn.split_graph(
    model,
    example_batch,          # one input, or a tuple, used only for shapes
    accumulated,
    optimizer,
    splits=1,
    cutoffadd=0.5,
    cutoffrem=1.0,
)
```

On a residual block `x + down(relu(up(x)))` this grows `up` and divides `down`'s incoming weights. `down`'s output stays the same width as `x`. A conv bottleneck grows the two middle convolutions and leaves the projection that meets the skip alone. A hidden unit that fans out to two linears divides both of them.

On CUDA, `loader_kwargs` pins host memory and defaults to a few workers. Pass `non_blocking=True` on `.to(device)` so the copy can overlap. On CPU the default is zero workers; both examples accept an explicit worker count, and the smoke script uses two.

## Deleting dead neurons

Removal is off unless you ask for it. `cutoffrem` of `0` or at least `1` deletes nothing, and `1` is the default, so a split call that does not mention removal only grows the network. Set `cutoffrem` to a fraction such as `0.1` and pass the `ActivationTracker` that watched training. That fraction of the deadest neurons is deleted first. The accumulated gradients are then index-mapped onto whoever remains, and the split ranks those survivors. A neuron that was deleted is not copied.

`delete_dead_neurons` is the same deletion without a following split. Either way the function changes: that neuron's outgoing contribution is gone. A ReLU that was already outputting zero does not move the function, because it was adding nothing.

The deadness rule depends on the activation. `splitnn.deadness_rule` states each one.

- **ReLU** is dead when the output is off (at or below `zero_tol`). A smaller mean breaks the tie.
- **ReLU6** is dead on either clamp, `0` or `6`. The zero clamp is removed first.
- **LeakyReLU, PReLU, ELU** (and CELU, SELU) are idle while the output stays non-positive.
- **GELU, SiLU, Swish, Mish** (and Hardswish, Softplus) have no hard off switch. The smallest absolute activations go. `near_tol` (default `1e-3`) decides "near zero".
- **Sigmoid** is dead near `0` or `1`. Time spent near `0`, the off state, goes first.
- **Tanh** is the other way around: a value near zero is healthy, and the rails near ±1 are dead. The negative rail goes first.
- **No activation** falls back to the smallest mean absolute output.

`ActivationTracker` keeps a few running sums per neuron, not the activations. A convolution reduces `(N, C, H, W)` over the batch and the spatial axes. A linear layer, including a token axis `(N, ..., C)`, reduces everything except the last dimension. CPU and CUDA use the same code; the sums live on the activation's device.

A following `nn.ReLU`, `nn.GELU`, and the other activation modules are detected from the registered layers. `F.relu` and the other functional forms are detected when you pass one example batch. You can also name the kind, pass the activation module, or pass a scorer `(stats) -> scores` where a higher score is deader.

```python
tracker = splitnn.ActivationTracker(model)
# F.relu is not a module. Either name it, or pass one batch so the graph can see it:
# tracker = splitnn.ActivationTracker(model, activations={"fc1": "relu"})
# tracker = splitnn.ActivationTracker(model, example_inputs=batch)

for x, y in loader:
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()

optimizer = splitnn.delete_dead_neurons(
    model,
    tracker,
    optimizer,
    percent=10,   # floor(0.10 * width) neurons in each hidden layer
    min_width=1,  # never delete the last neuron of a layer
)

# Or delete that same fraction, then split whoever is left:
optimizer = splitnn.split_neurons(
    model,
    accumulated,
    optimizer,
    cutoffadd=0.5,
    cutoffrem=0.1,   # off when this is 0 or >= 1
    tracker=tracker,
)
```

`percent=10` of 4 neurons removes nothing, because `floor(0.4)` is 0. `percent=100` leaves `min_width` neurons, and those are the least dead. Ties break toward the lower index.

The last linear or convolution is the output head and is never pruned. Surviving outgoing weights are copied, not divided (a deletion is not a split). A batch-norm sitting on a pruned layer loses those channels, including its running stats. A per-channel PReLU slope is kept with its neuron; one shared slope stays as it is. Adam and SGD moments are index-mapped onto the new shapes, so the next `step` matches the new parameter shapes.

Do this between epochs. The deletion removes the tracker's hooks, because the width changed. The old sums stay readable and still describe the previous width. Build a new tracker if you want fresh statistics.

A skip locks the width on both sides of the add. Pass `example_inputs` (one batch `forward` accepts) to prune only the sites `split_graph` would grow. The residual branch stays put, and a hidden unit that feeds two layers updates both of them. Without `example_inputs`, layers are paired in registration order, which is the same rule as `split_neurons` and is wrong for a fan-out or for a skip that is not the last layer.

```python
optimizer = splitnn.delete_dead_neurons(
    model,
    tracker,
    optimizer,
    percent=10,
    example_inputs=x[:1],
)
```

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

`examples/cifar10_limited_trial.py` repeats both protocols as a three-arm study (`dice_split`, `split`, and a control built at the `dice_split` width). `MODE=timed` is the 7-minute budget. `MODE=untimed` trains until test accuracy peaks, then for twice as many epochs as it took to get there, with `MAX_EPOCHS` as a cap. The JSON and a per-epoch checkpoint are written as it goes, so a restart resumes the unfinished run.

The unlimited-time notes are also where accumulation switched from signed gradients to magnitudes. Signed values cancelled, the histogram was not the log-normal the cutoff assumes, and the first layer split far more often than the later ones. Magnitudes fixed that, and the cutoff moved to "mean times `(1 + cutoffadd)`".

## Limits

- Layers are paired in the order they were registered. That order has to be the order of `forward`. On a transformer, call `split_ffn_neurons` instead of `split_neurons`. It grows the feed-forward hidden size and leaves `d_model` alone.
- `Conv1d` and `Conv2d` with `groups != 1` cannot be the layer that *receives* a split. `LayerNorm` between splittable layers is rejected. GPT-2's transposed `Conv1D` feed-forward is not an `nn.Linear`. The old file had an unfinished GRU splitter; `split_neurons` never called it, and it is not in this package.
- The forward pass has to follow the grown widths.
- Neuron removal changes the function. A pure split does not. `delete_dead_neurons` never prunes the output layer and will not shrink a layer below `min_width`. Pass `example_inputs` when the forward has a skip or a fan-out.
- Grouped convolutions are not pruned. A `LayerNorm` between two neurons is rejected, the same limit as `split_neurons`.
- `max_params` is checked once per call.
- Dice roll scores one initialization at a time on the cached batches. It does not stack the candidates.

## Layout

- `splitnn/` — the library, including `split_ffn_neurons` for transformers and `dead.py` for activation statistics and percentage deletion
- `examples/synthetic_smoke.py` — short end-to-end run
- `examples/image_classifier.py` — MNIST or CIFAR-10
- `examples/transformer_ffn.py` — split feed-forward neurons, save, keep training
- `examples/double_head.py` — score each attention head on its own loss, double the heavy ones
- `tests/` — output preservation, transformer FFN splits, and training through a split
- `Research/` — the original trials, left as they were
- `Deprecated/` — the 2021 sources, including `splitnn-v1.04.py`
- `neural-network-granularity.xls` — the spreadsheet check of the identity

## License

GPL-2.0-only. There is no warranty. See [LICENSE](LICENSE).
