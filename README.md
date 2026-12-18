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
model = L3MNTP(cs=32, ps=4, az=51, dz=1024)
model.initialize(codec)
model.learn("the")
step = model.handle("river")
print(step.predicted_word, step.log_probability, step.assigned_state)
next_word, probability = model.predict()
```

`learn` warms up without scoring the vocabulary. `handle` scores the supplied
word before updating the model. Its result contains the observed word's natural
log probability and its surprise in nats (`step.score`). Use
`exp(mean_surprise)` for perplexity. Each `predict` call samples a new hidden
belief. Map absent tokens to `<unk>` before passing them to the model.

L3MNTP keeps the Dirichlet state layer and learns per-context Beta–Bernoulli
bit counts. The decoder normalizes embedding likelihoods over SBWE rows.
After scoring each word, the model assigns it to the state that maximizes
the log transition prior plus `likelihood_weight` times the embedding log
likelihood under that state's own bit counts. The default weight of 1
gives MAP assignment. A weight of 0 uses only the transition prior.
`step.predicted_state` comes from the forecast and `step.assigned_state`
includes evidence from the incoming word. The state indices range from
0 to `cs - 1`. The extra state statistics use `8 * cs * (dz + 1)` bytes.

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

