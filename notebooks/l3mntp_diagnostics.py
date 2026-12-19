"""Controlled next-word experiments for l3mntp_wikitext2.ipynb.

Trace the real online model, then vary only how layer 2 selects a record.
The tests here use unit observation weights and streams below memory capacity.
"""

from collections import Counter, defaultdict

import numpy as np
from scipy.special import logsumexp

from wnnlib.algos.L3MNTP import L3MNTP
from wnnlib.vgram.VGRAMCountMemory import VGRAMCountMemory


class TraceMemory(VGRAMCountMemory):
    """Capture the actual lookup and update without performing extra recalls."""

    def _match(self, pattern):
        self.last_match = super()._match(pattern)
        return self.last_match

    def recall(self, pattern):
        result = super().recall(pattern)
        self.read_key = pattern.copy()
        self.read_index = self.last_match if self.last_match is not None else -1
        return result

    def update(self, pattern, active_bits, weight=1.0):
        if self.size == len(self.patterns):
            raise ValueError("Replay requires a stream without record eviction.")
        super().update(pattern, active_bits, weight)
        self.write_index = self.last_match if self.last_match is not None else self.size - 1


def trace(codec, train, test, seed, settings):
    """Run one independent warm-up and score each evaluation word before learning it."""
    np.random.seed(seed)
    model = L3MNTP(**settings)
    if model.learning_rate != 1:
        raise ValueError("Replay assumes unit observation weights.")
    model.initialize(codec, word_counts=Counter(train))
    memory = TraceMemory(model.cs + model.ps, model.dz, model.max_contexts,
                         model.observation_distance, model.forgetting_factor)
    model.wnn_layer2 = memory
    rows, keys = [], []
    for i, word in enumerate(train + test):
        row = dict(actual=codec.word_to_id[word])
        if i < len(train):
            model.learn(word)
        else:
            step = model.handle(word)
            p = model.log_word_probabilities
            y = step.observed_id
            # Preserve the vocabulary's tie order.
            rank = 1 + np.count_nonzero(p > p[y]) + np.count_nonzero(p[:y] == p[y])
            row.update(pred=step.predicted_id, rank=rank, nll=step.score,
                       confidence=np.exp(p[step.predicted_id]), state=step.predicted_state)
        keys.append((memory.read_key, model.bs_n_n_1.copy()))
        row.update(read=memory.read_index, write=memory.write_index,
                   state_mode=model.recalled_state_weights.argmax(),
                   obs_total=model.recalled_context_weight)
        rows.append(row)
    return np.array(keys), rows


def _addresses(keys, rows, variant, settings):
    if variant == "same_key":
        # Layer 2 never feeds back into layer 1, so its query stream stays fixed.
        # A single dummy bit is enough to reproduce lookup and record creation.
        memory = TraceMemory(keys.shape[-1], 1, settings.get("max_contexts", 4096),
                             settings["observation_distance"])
        for key in keys[:, 0]:
            memory.recall(key)
            memory.update(key, [0])
            yield memory.read_index, memory.write_index
    elif variant == "original":
        for row in rows:
            yield row["read"], row["write"]
    elif variant in ("previous_word", "buckets"):
        previous = -2  # Separate start record. -1 denotes a lookup miss.
        for row in rows:
            yield previous, previous
            previous = row["actual"] if variant == "previous_word" else row["actual"] % 32
    elif variant == "pooled":
        for _ in rows:
            yield 0, 0
    else:
        raise ValueError(variant)


def _bit_scores(codec, odds, prior, temperature, ids):
    """Batch the same sparse log-odds computation as SBWE.score_vocabulary."""
    preds, losses, no_prior = [], [], []
    for i in range(0, len(ids), 32):
        x = (codec.embedding_matrix @ np.ascontiguousarray(odds[i:i + 32].T)).T.copy()
        no_prior.extend(x.argmax(axis=1))
        x += prior
        x /= temperature
        preds.extend(x.argmax(axis=1))
        losses.extend(logsumexp(x, axis=1) - x[np.arange(len(x)), ids[i:i + len(x)]])
    return np.asarray(preds), np.asarray(losses), np.asarray(no_prior)


def replay(codec, settings, train_size, keys, rows, variant):
    """Keep the decoder and forgetting factor fixed. Also track a word-count readout."""
    y = np.array([r["actual"] for r in rows])
    prior = settings["prior_weight"] * np.log1p(np.bincount(y[:train_size], minlength=codec.total))
    fallback = prior.argmax()
    alpha = settings["kappa_z"] * (settings["az"] / codec.hdim)
    beta = settings["kappa_z"] * (1 - settings["az"] / codec.hdim)
    bits = defaultdict(lambda: np.zeros(codec.hdim))
    words = defaultdict(Counter)
    total = defaultdict(float)
    decay = settings["forgetting_factor"]
    odds, modes, present = [], [], []
    for i, (read, write) in enumerate(_addresses(keys, rows, variant, settings)):
        if i >= train_size:
            if variant == "original":
                np.testing.assert_allclose(total[read], rows[i]["obs_total"])
            values = words[read]
            modes.append(min(values, key=lambda w: (-values[w], w)) if values else fallback)
            present.append(y[i] in values)
            odds.append(np.log(alpha + bits[read]) - np.log(beta + (total[read] - bits[read])))
        # Only the updated record ages. Its current target is added after scoring.
        for wid in words[write]:
            words[write][wid] *= decay
        words[write][y[i]] += 1.0
        bits[write] *= decay
        bits[write] += codec.vectors[codec.words[y[i]]]
        total[write] = total[write] * decay + 1.0
    truth = y[train_size:]
    pred, nll, no_prior = _bit_scores(codec, np.array(odds), prior, settings["temperature"], truth)
    if variant == "original":
        np.testing.assert_array_equal(pred, [r["pred"] for r in rows[train_size:]])
        np.testing.assert_allclose(nll, [r["nll"] for r in rows[train_size:]], atol=1e-10, rtol=0)
    return dict(pred=pred, nll=nll, no_prior=no_prior, mode=np.array(modes),
                present=np.array(present), records=sum(v > 0 for v in total.values()))


def lexical_baselines(y, train_size, vocab_size):
    """Score smoothed online n-grams with a fixed backoff strength of five."""
    unigrams = Counter()
    bigrams, trigrams = defaultdict(Counter), defaultdict(Counter)
    outputs = {name: [] for name in ("unigram", "bigram", "trigram")}
    repeated = []
    for i, target in enumerate(y):
        bi = bigrams[y[i - 1]] if i else Counter()
        tri = trigrams[tuple(y[i - 2:i])] if i >= 2 else Counter()
        if i >= train_size:
            repeated.append(target in bi)
            mode = min(unigrams, key=lambda w: (-unigrams[w], w))
            n_bi, n_tri = bi.total(), tri.total()

            def p1(w):
                return (unigrams[w] + 1 / vocab_size) / (i + 1)

            def p2(w):
                return (bi[w] + 5 * p1(w)) / (n_bi + 5)

            def p3(w):
                return (tri[w] + 5 * p2(w)) / (n_tri + 5)

            # Tokens absent from the continuation counts inherit the lower-order ranking.
            for name, score, candidates in (
                ("unigram", p1, {mode}),
                ("bigram", p2, {mode, *bi}),
                ("trigram", p3, {mode, *bi, *tri}),
            ):
                pred = min(candidates, key=lambda w: (-score(w), w))
                outputs[name].append((pred, -np.log(score(target))))
        unigrams[target] += 1
        bi[target] += 1
        tri[target] += 1
    return {name: dict(pred=np.array([p for p, _ in pairs]), nll=np.array([l for _, l in pairs]))
            for name, pairs in outputs.items()}, np.array(repeated)


def _pairs(values):
    return sum(n * (n - 1) // 2 for n in Counter(values).values())


def routing_stats(rows, start):
    """Compare read/write alignment and repeatability of the retrieved record."""
    evaluation = rows[start:]
    reads = Counter(r["read"] for r in evaluation)
    writes = Counter(r["write"] for r in evaluation)
    contexts = [(prev["actual"], now["read"])
                for prev, now in zip(rows[start - 1:], evaluation) if now["read"] >= 0]
    repeated = _pairs(w for w, _ in contexts)
    pairs = len(contexts) * (len(contexts) - 1) // 2
    return dict(
        same_record=np.mean([r["read"] == r["write"] for r in evaluation]),
        independent_match=sum(reads[k] * writes[k] for k in reads) / len(evaluation)**2,
        same_read_any=_pairs(idx for _, idx in contexts) / pairs if pairs else np.nan,
        same_read_after_same_word=_pairs(contexts) / repeated if repeated else np.nan,
        distinct_top_states=len({r["state"] for r in evaluation}),
        distinct_transition_modes=len({r["state_mode"] for r in evaluation}),
        top5=np.mean([r["rank"] <= 5 for r in evaluation]),
        top10=np.mean([r["rank"] <= 10 for r in evaluation]),
        confidence=np.mean([r["confidence"] for r in evaluation]),
    )


def compare(codec, train, evaluation, split, seeds, settings):
    """Return per-seed measurements and one row per deterministic control.

    Pass lists of vocabulary words, with unknowns already mapped by the caller.
    The notebook supplies explicit az, kappa_z, observation_distance, temperature,
    prior_weight and forgetting_factor settings for the layer 2 controls.
    """
    start = len(train)
    ids = [codec.word_to_id[w] for w in train + evaluation]
    truth = np.array(ids[start:])
    baselines, repeated = lexical_baselines(ids, start, codec.total)
    alpha = np.array([w.isalpha() for w in evaluation])
    common = [codec.word_to_id["."], codec.word_to_id["the"]]

    def summarize(name, seed, result):
        pred = result["pred"]
        correct = pred == truth
        loss = result["nll"].mean()
        stats = dict(split=split, model=name, seed=seed, tokens=len(truth), hits=correct.sum(),
                     accuracy=correct.mean(), mean_loss=loss, perplexity=np.exp(loss),
                     distinct_predictions=len(set(pred)), common_predictions=np.isin(pred, common).sum(),
                     common_targets=np.isin(truth, common).sum(),
                     alpha_tokens=alpha.sum(), alpha_hits=correct[alpha].sum(),
                     repeated_bigrams=repeated.sum(), repeated_hits=correct[repeated].sum())
        if "records" in result:
            stats.update(records=int(result["records"]), target_in_record=result["present"].sum(),
                         word_mode_hits=(result["mode"] == truth).sum(),
                         no_prior_hits=(result["no_prior"] == truth).sum(),
                         no_prior_common=np.isin(result["no_prior"], common).sum())
        return stats

    records = []
    for i, seed in enumerate(seeds):
        keys, rows = trace(codec, train, evaluation, seed, settings)
        variants = ["original", "same_key"]
        if i == 0:
            variants.extend(["pooled", "buckets", "previous_word"])
        for name in variants:
            result = replay(codec, settings, start, keys, rows, name)
            stats = summarize(name, seed if name in ("original", "same_key") else None, result)
            if name == "original":
                stats.update(routing_stats(rows, start))
                distance = np.count_nonzero(keys[start:, 0] != keys[start:, 1], axis=1)
                stats["belief_pair_within_radius"] = np.mean(distance <= settings["observation_distance"])
            records.append(stats)
    records.extend(summarize(name, None, result) for name, result in baselines.items())
    return records
