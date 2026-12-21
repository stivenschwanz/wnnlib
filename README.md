# Weightless Neural Networks library (wnnlib)

## Setup

Clone the repository:
```bash
git clone https://github.com/stivenschwanz/wnnlib
cd wnnlib
```

Install required system packages:
```bash
sudo apt install python3-pip python3.12-venv
```

Create the virtual environment:
```bash
python3 -m venv .venv
```

Activate the virtual environment:
```bash
source .venv/bin/activate
```


Add the source folder permanently to the Python path:
```bash
echo "$(pwd)/src" > `echo $VIRTUAL_ENV/lib/python*/site-packages/`src.pth
```

Install required Python packages:
```bash
pip3 install -r requirements.txt
```

## Run experiments

Activate the virtual environment:
```bash
source .venv/bin/activate
```

Toy anomaly detection problems:
```bash
python3 -m unittest test/test_npclad.py
```

### Online next-word prediction

The [WikiText-2 notebook](notebooks/l3mntp_wikitext2.ipynb) runs a validation
sweep and measures online perplexity and top-1 accuracy. Install `datasets`
in the notebook kernel and fetch `data/glove_sparse_6B_1024d.txt` using Git LFS.
The notebook processes short prefixes by default and scores all 400,001 words.

```python
from wnnlib.algos.L3MNTP import L3MNTP
from wnnlib.codecs.SBWE import SBWE

codec = SBWE()
codec.load("data/glove_sparse_6B_1024d.txt", binary=True)
model = L3MNTP(context_decay=0.8)
model.initialize(codec)
model.learn("the")
step = model.handle("river")
print(step.predicted_word, step.log_probability, step.assigned_state)
print(step.assigned_states)  # All 16 active positions.
next_word, probability = model.predict()
```

`learn` warms up the model without returning a score. `handle` scores the supplied
word before updating the model. Its result contains the observed word's natural
log probability and its surprise in nats (`step.score`). Use
`exp(mean_surprise)` for perplexity. Map absent tokens to `<unk>` before
passing them to the model.

#### Random hidden states

By default, `initialize()` draws a Boolean `model.hidden_state` with 16
distinct active positions out of 1,024. Set `ps` and `cs` to change these
sizes. Seed NumPy before initialization to reproduce the draws. The model
uses a separate random stream for these masks.

The model compares the top predicted vocabulary ID to the observed ID
before learning. A hit keeps the mask. A miss draws a different mask,
independently of the observed embedding. Both `learn()` and `handle()`
score the vocabulary for this comparison. Repeated calls to `predict()`
reuse the same pending forecast until the next word is processed.

Each active position receives `1 / ps` of the learning weight. Layer 1
learns the transition from the previous context and belief. Layer 2
learns the observed embedding at the key encoding the assigned mask.
The key has `cs + ps` bits (1,040 by default) because it includes one
zero separator per category. The read key still comes from the sampled
forecast. Use `step.assigned_states` for the full set of active indices.
The scalar `step.assigned_state` gives the first maximum weight, which
can be shared by different masks.

#### Inspect a filtering iteration

Open [the filter inspector](notebooks/l3mntp_filter.html) locally in a modern
browser. It includes 32 recorded WikiText-2 words after 1,000 warm-up words
using the earlier posterior assignment.
Use the arrow keys to change words and **1–5** to inspect context, sampled
state probabilities, word scores, posterior assignment and memory updates.
Select a state or bit to track it across words. Try iterations **1008** and
**1009** to compare reads and writes to the same and different records.

The [inspection notebook](notebooks/l3mntp_filter.ipynb) records new runs
with random assignment. The Assignment view shows the mask before and
after each prediction.
`capture(model, tokens)` calls `handle` once per token and advances the
supplied model. Browsing or exporting a recorded step makes no further draws.

#### Recent context in layer 1

The [architecture diagram](figs/l3mntp_architecture.pdf) follows one
posterior-mode prediction through both memories. In both modes, after
learning word $t$, layer 1 uses
the last $m = \min(t, \texttt{sub\_seq\_len})$ embeddings to form the
next context. With $\gamma$ set by `context_decay`, bit $i$ has frequency

$$
F_{t,i} = \frac{\sum_{a=0}^{m-1} \gamma^a z_{t-a,i}}
                {\sum_{a=0}^{m-1} \gamma^a}.
$$

For the example above the weights are 1, 0.8, 0.64 and 0.512, newest first.
The model selects the `symbol_bits` highest positive frequencies (default
`az`). Ties favor the most recent activation and then the lowest bit index.
During warm-up the symbol can have fewer active bits. Inspect the normalized
frequencies and binary symbol with `model.context_frequencies` and
`model.context_symbol`.

The next layer 1 key concatenates this symbol and the updated belief.
The state likelihood and layer 2 still use the raw word embedding.
`context_decay=0` (default) uses only the latest word, and `1` gives
all words in the window equal weight. The separate `forgetting_factor`
discounts stored evidence when a memory is updated.

By default layer 1 stores a transition from the empty word history to
the first token. Set `learn_initial_transition=False` to start storing
transitions at the second token. The first token still updates the state
counts, assigned belief, observation memory and word history. This option
matters at large Hamming radii. Every subsequent key is within
`symbol_bits + 2 * ps` bits of the initial key. After each forecast,
`model.recalled_state_weights` shows the evidence above the prior for
each state, measured before the current token is learned.

#### Posterior state assignment

Use `state_assignment="posterior"` to reproduce the earlier WikiText-2 experiments.
In this mode, `learn()` skips vocabulary scoring and each `predict()` samples
a new forecast. L3MNTP keeps the Dirichlet state layer and learns per-context Beta–Bernoulli
bit counts. The decoder normalizes embedding likelihoods over SBWE rows.
After scoring each word, the model ranks states by the log transition
prior plus `likelihood_weight` times the embedding log likelihood under
each state's own bit counts. A weight of 0 uses only the transition prior.

The default `top_k=1` assigns the entire observation to the highest-scoring
state (MAP). Set `top_k=4` to share the observation among the four highest
scores, or `top_k=cs` to use every state. The model divides the retained
scores by `state_temperature` (default 1) and applies softmax. This is
independent of the word decoder's `temperature`. Seed NumPy before
`initialize()` to reproduce random tie priorities at a soft cutoff.

After `learn()` or `handle()`, `model.responsibilities` contains the last
assignment weights in state order. Each state with weight `r` receives
`learning_rate * r` transition and observation evidence and retains
`forgetting_factor ** r` of its previous bit evidence. The belief memory
still receives one full update per token. `step.predicted_state` comes
from the forecast and `step.assigned_state` is the index with the largest
responsibility after observing the word. State indices range from 0 to
`cs - 1`. The state bit counts and totals use `8 * cs * (dz + 1)` bytes
regardless of `top_k`.

For embeddings with uneven activation frequencies, pass training-only
`word_counts` to `initialize`. The model uses their average bit frequencies,
smoothed with one uniform pseudo-observation, as its state prior means.
Without counts it uses `az / dz` for every bit. This uniform prior can
concentrate learning in one state. Inspect `model.state_totals` after warm-up.
`kappa_state` controls the strength of the state prior and defaults to
`kappa_z`. The separate `prior_weight` controls the lexical prior in word scoring.

`max_contexts` bounds the number of observation contexts. It leaves the
vocabulary intact. Existing experiments using `cz`, `pz`, `alphaz` and the
six-value return tuple can use
`from wnnlib.algos.SlotL3MNTP import SlotL3MNTP as L3MNTP`.

## Run all unit tests using PyTest

Run all tests under the ./tests folder:
```bash
pytest
```

## Generate distribution archives

Make sure you have the latest version of PyPA’s build installed:
```bash
python3 -m pip install --upgrade build
```

Build the distribution archives:
```bash
python3 -m build
```

Install twine to upload the distribution packages:
```bash
python3 -m pip install --upgrade twine
```

Upload the distribution packages:
```bash
python3 -m twine upload --repository testpypi dist/*
```

