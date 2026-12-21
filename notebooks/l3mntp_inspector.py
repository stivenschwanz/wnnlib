"""Record and replay short segments of a real L3MNTP stream offline."""

import base64
import gzip
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np


def _context(model):
    ids = [i for i in model.curr_sub_seq if i is not None]
    state = None if model.hidden_state is None else np.flatnonzero(model.hidden_state).tolist()
    return dict(words=[model.words[i] for i in ids], ids=ids, hidden_state=state,
                frequencies=model.context_frequencies.tolist(),
                symbol=np.flatnonzero(model.context_symbol).tolist(),
                belief=np.flatnonzero(model.bs_n_n_1).tolist())


def _lookup(memory, key, match, writing):
    """Snapshot a real lookup before recall or learning can change the record."""
    index = match
    distance = None
    if match is not None:
        distance = int(np.count_nonzero(memory.patterns[match] != key))
        action = "update" if writing else "hit"
    else:
        if memory.size:
            distance = int(np.count_nonzero(memory.patterns[:memory.size] != key, axis=1).min())
        action = "miss"
        if writing:
            # VGRAMCountMemory allocates a new row or replaces the first LFU
            # row. Its frequencies already reflect this step's read.
            if memory.size < len(memory.patterns):
                index, action = memory.size, "create"
            else:
                index, action = memory.frequencies.argmin(), "replace"

    # Runs of ones between zero separators encode the actual categorical draws.
    draws = np.diff(np.flatnonzero(~key), prepend=-1) - 1
    return dict(key=np.flatnonzero(key).tolist(), draws=draws.tolist(),
                index=None if index is None else int(index), distance=distance,
                action=action, size=memory.size,
                total=0.0 if index is None else float(memory.totals[index]),
                counts=([0.0] * memory.counts.shape[1] if index is None
                        else memory.counts[index].tolist()))


def _scores(model, observed, top_n):
    """Keep the leaders and target, respecting argmax's vocabulary tie order."""
    logp = model.log_word_probabilities
    order = np.argsort(-logp, kind="stable")
    rank = int(np.flatnonzero(order == observed)[0]) + 1
    rows = list(enumerate(order[:top_n], 1))
    if rank > top_n:
        rows.append((rank, observed))
    return [dict(rank=r, id=int(i), word=model.words[i], logp=float(logp[i]),
                 prior=0.0 if model.log_prior is None else float(model.log_prior[i]))
            for r, i in rows]


def _step(model, word, top_n):
    memory = model.wnn_layer2
    match = memory._match
    assign = model.state_responsibilities
    lookups = []
    step = dict(input=word, before=_context(model), totals_before=model.state_totals.tolist())
    if model._pending_forecast is not None:
        # predict() already performed this read. Inspect its key without
        # recalling again or incrementing the record's access frequency.
        _, key = model._pending_forecast
        lookups.append(_lookup(memory, key, match(key), writing=False))

    def observe_match(key):
        index = match(key)
        lookups.append(_lookup(memory, key, index, writing=bool(lookups)))
        return index

    def observe_assignment(vector, alpha_s):
        weights = assign(vector, alpha_s)
        # _update increments this same array in place after assignment.
        step["alpha_before"] = alpha_s.tolist()
        step["alpha_after"] = alpha_s
        step["state_counts"] = {
            str(i): dict(before=model.state_counts[i].tolist()) for i in np.flatnonzero(weights)
        }
        return weights

    # Instance-local observers delegate once and are removed even on error.
    # Calling predict() or making a second recall would change the stream.
    with patch.object(memory, "_match", observe_match), \
            patch.object(model, "state_responsibilities", observe_assignment):
        result = model.handle(word)

    read, write = lookups
    write.update(total_after=float(memory.totals[write["index"]]),
                 counts_after=memory.counts[write["index"]].tolist(), size_after=memory.size)
    for state, rows in step["state_counts"].items():
        rows["after"] = model.state_counts[int(state)].tolist()
    step.update(asdict(result), assigned_states=list(result.assigned_states),
                iteration=model.n_1, observed_word=model.words[result.observed_id],
                observed_bits=np.flatnonzero(model.z_n).tolist(),
                transition_learned=bool(model.learn_initial_transition or model.n_1 > 1),
                alpha_after=step["alpha_after"].tolist(), pi=model.pis_n_1_n.tolist(),
                recalled_weight=model.recalled_state_weight, read=read, write=write,
                bit_probabilities=model.bit_probabilities.tolist(),
                scores=_scores(model, result.observed_id, top_n),
                responsibilities=model.responsibilities.tolist(),
                totals_after=model.state_totals.tolist(), after=_context(model))
    return step


def capture(model, tokens, *, top_n=8, label="Token stream"):
    """Run handle once per token on an initialized (possibly warm) L3MNTP.

    This advances the supplied stream. Use it in place of an evaluation loop,
    with exclusive access to the model. Pass vocabulary tokens as for handle().
    Keep runs short. Each snapshot holds full state and bit vectors, bit counts
    for states receiving weight, and only the top_n words plus the target.
    Context and belief bit lists are zero-based active positions.
    """
    if model.codec is None:
        raise ValueError("Initialize the model before capturing a trace.")
    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    if isinstance(tokens, str):
        raise TypeError("Pass an iterable of tokens, such as sentence.split().")
    keys = ("cs", "ps", "az", "dz", "sub_seq_len", "symbol_bits", "context_decay",
            "state_distance", "observation_distance", "kappa_state", "kappa_z",
            "learning_rate", "forgetting_factor", "top_k", "temperature", "state_temperature",
            "prior_weight", "likelihood_weight", "max_contexts", "learn_initial_transition")
    config = {name: getattr(model, name) for name in keys}
    config.update(alpha_s=float(model.alpha_s_0[0]), vocabulary=len(model.words),
                  state_assignment=model.state_assignment)
    steps = [_step(model, token, top_n) for token in tokens]
    if not steps:
        raise ValueError("Supply at least one token.")
    return dict(label=label, config=config, steps=steps)


def render_html(trace):
    """Embed a trace in the standalone viewer. The bundled example stays intact."""
    template = Path(__file__).with_name("l3mntp_filter.html").read_text(encoding="utf-8")
    marker = '<script id="trace" type="application/octet-stream">'
    start = template.index(marker) + len(marker)
    end = template.index("</script>", start)
    raw = json.dumps(trace, allow_nan=False, separators=(",", ":"), default=lambda x: x.item())
    payload = base64.b64encode(gzip.compress(raw.encode(), mtime=0)).decode("ascii")
    return template[:start] + "\n" + payload + "\n" + template[end:]
