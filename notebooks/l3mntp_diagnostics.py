"""Controlled next-word experiments for l3mntp_wikitext2.ipynb.

Run the real online model under each assignment policy. For decoder controls,
replay fixed traces while varying the layer 2 lookup or observation prior.
The tests here use unit observation weights and streams below memory capacity.
"""

from collections import Counter, defaultdict

import numpy as np
from scipy.special import logsumexp

from wnnlib.algos.L3MNTP import L3MNTP
from wnnlib.vgram.VGRAMCountMemory import VGRAMCountMemory


def _rank(scores, target):
    """One-based target rank, breaking ties in vocabulary order as in argmax."""
    higher = np.count_nonzero(scores > scores[target])
    tied_before = np.count_nonzero(scores[:target] == scores[target])
    return 1 + higher + tied_before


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


def _trace_model(codec, train, seed, settings):
    np.random.seed(seed)
    model = L3MNTP(**settings)
    if model.learning_rate != 1:
        raise ValueError("Replay assumes unit observation weights.")
    model.initialize(codec, word_counts=Counter(train))
    memory = TraceMemory(model.cs + model.ps, model.dz, model.max_contexts,
                         model.observation_distance, model.forgetting_factor)
    model.wnn_layer2 = memory
    return model


def _trace_word(model, word, warmup):
    memory = model.wnn_layer2
    row = dict(actual=model.word_to_id[word])
    if warmup:
        model.learn(word)
    else:
        step = model.handle(word)
        p = model.log_word_probabilities
        y = step.observed_id
        row.update(pred=step.predicted_id, rank=_rank(p, y), nll=step.score,
                   confidence=np.exp(p[step.predicted_id]), state=step.predicted_state,
                   state_weight=model.recalled_state_weight)
    row.update(read=memory.read_index, write=memory.write_index,
               assigned=tuple(np.flatnonzero(model.responsibilities).tolist()),
               state_mode=model.recalled_state_weights.argmax(),
               obs_total=model.recalled_context_weight)
    return (memory.read_key, model.bs_n_n_1.copy()), row


def trace(codec, train, test, seed, settings):
    """Run one independent warm-up and score each evaluation word before learning it."""
    model = _trace_model(codec, train, seed, settings)
    rows, keys = [], []
    for i, word in enumerate(train + test):
        key, row = _trace_word(model, word, i < len(train))
        keys.append(key)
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
    preds, losses, no_prior, ranks = [], [], [], []
    for i in range(0, len(ids), 32):
        x = (codec.embedding_matrix @ np.ascontiguousarray(odds[i:i + 32].T)).T.copy()
        no_prior.extend(x.argmax(axis=1))
        x += prior
        x /= temperature
        x -= logsumexp(x, axis=1, keepdims=True)
        targets = ids[i:i + len(x)]
        preds.extend(x.argmax(axis=1))
        losses.extend(-x[np.arange(len(x)), targets])
        ranks.extend(_rank(row, y) for row, y in zip(x, targets, strict=True))
    return dict(pred=np.asarray(preds), nll=np.asarray(losses), no_prior=np.asarray(no_prior),
                rank=np.asarray(ranks))


def bigram_bit_priors(codec, ids, az, kappa_global, kappa_bigram):
    """Yield the prior mean of each bit before incorporating the next word.

    Both levels use cumulative, unit-weight counts. The denominator for a
    preceding word counts only occurrences with an observed continuation.
    An unseen context inherits the global mean. Layer 2 decays independently.
    """
    if not all(np.isfinite(k) and k > 0 for k in (kappa_global, kappa_bigram)):
        raise ValueError("Both smoothing strengths must be finite and positive.")
    global_bits = np.full(codec.hdim, kappa_global * (az / codec.hdim))
    context_bits = defaultdict(lambda: np.zeros(codec.hdim))
    totals = Counter()
    previous = None
    for i, word_id in enumerate(ids):
        mean = global_bits / (i + kappa_global)
        if totals[previous]:
            mean = (context_bits[previous] + kappa_bigram * mean) / (totals[previous] + kappa_bigram)
        yield mean
        vector = codec.vectors[codec.words[word_id]]
        global_bits += vector
        if previous is not None:
            context_bits[previous] += vector
            totals[previous] += 1
        previous = word_id


def replay(codec, settings, train_size, keys, rows, variant, *, smoothing=None):
    """Replay fixed lookups, optionally using (global, bigram) bit prior strengths."""
    y = np.array([r["actual"] for r in rows])
    prior = settings["prior_weight"] * np.log1p(np.bincount(y[:train_size], minlength=codec.total))
    fallback = prior.argmax()
    rho = settings["az"] / codec.hdim
    means = bigram_bit_priors(codec, y, settings["az"], *smoothing) if smoothing is not None else None
    bits = defaultdict(lambda: np.zeros(codec.hdim))
    words = defaultdict(Counter)
    total = defaultdict(float)
    decay = settings["forgetting_factor"]
    odds, modes, present = [], [], []
    for i, (read, write) in enumerate(_addresses(keys, rows, variant, settings)):
        mean = next(means) if means is not None else rho
        if i >= train_size:
            if variant == "original":
                np.testing.assert_allclose(total[read], rows[i]["obs_total"])
            values = words[read]
            modes.append(min(values, key=lambda w: (-values[w], w)) if values else fallback)
            present.append(y[i] in values)
            alpha = settings["kappa_z"] * mean
            beta = settings["kappa_z"] * (1 - mean)
            odds.append(np.log(alpha + bits[read]) - np.log(beta + (total[read] - bits[read])))
        # Only the updated record ages. Its current target is added after scoring.
        for wid in words[write]:
            words[write][wid] *= decay
        words[write][y[i]] += 1.0
        bits[write] *= decay
        bits[write] += codec.vectors[codec.words[y[i]]]
        total[write] = total[write] * decay + 1.0
    truth = y[train_size:]
    scores = _bit_scores(codec, np.array(odds), prior, settings["temperature"], truth)
    if variant == "original" and smoothing is None:
        np.testing.assert_array_equal(scores["pred"], [r["pred"] for r in rows[train_size:]])
        np.testing.assert_allclose(scores["nll"], [r["nll"] for r in rows[train_size:]], atol=1e-10, rtol=0)
    return dict(**scores, mode=np.array(modes), present=np.array(present),
                records=sum(v > 0 for v in total.values()))


def prior_trial(codec, settings, train_size, keys, rows, split, seed, smoothing=None):
    """Score A (uniform) or C (global then previous-word bit means) on one trace."""
    result = replay(codec, settings, train_size, keys, rows, "original", smoothing=smoothing)
    if smoothing is None:
        np.testing.assert_array_equal(result["rank"], [r["rank"] for r in rows[train_size:]])
    ids = [r["actual"] for r in rows]
    seen = set()
    repeated = []
    for i, word_id in enumerate(ids):
        pair = (ids[i - 1] if i else None, word_id)
        if i >= train_size:
            repeated.append(pair in seen)
        seen.add(pair)
    truth = ids[train_size:]
    pred = result["pred"]
    correct = pred == truth
    common = [codec.word_to_id[w] for w in (".", "the") if w in codec.word_to_id]
    loss = result["nll"].mean()
    k0, k1 = smoothing if smoothing is not None else (None, None)
    return dict(split=split, experiment="A" if smoothing is None else "C", seed=seed,
                kappa_global=k0, kappa_bigram=k1, kappa_z=settings["kappa_z"],
                tokens=len(truth), hits=correct.sum(), accuracy=correct.mean(),
                top5=np.mean(result["rank"] <= 5), mean_loss=loss, perplexity=np.exp(loss),
                distinct_predictions=len(set(pred)), common_predictions=np.isin(pred, common).sum(),
                repeated_bigrams=sum(repeated), repeated_hits=correct[repeated].sum())


def select_prior(trials):
    """Choose C by pooled validation accuracy, then lower mean log loss."""
    results = defaultdict(list)
    for row in trials:
        if row["split"] == "validation" and row["experiment"] == "C":
            results[row["kappa_global"], row["kappa_bigram"]].append(row)

    def key(params):
        group = results[params]
        n = sum(r["tokens"] for r in group)
        return (-sum(r["hits"] for r in group) / n,
                sum(r["mean_loss"] * r["tokens"] for r in group) / n)

    return min(results, key=key)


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


def assignment_metrics(codec, rows, train_size, split, seed, assignment):
    """Summarize a scored stream, including the transition from the last warm-up word.

    Compare the sets of active indices. A posterior weight can change without
    changing that set. Read misses count as zero evidence and as different
    records from the subsequent write.
    """
    if not 0 < train_size < len(rows):
        raise ValueError("Supply both warm-up and evaluation words.")
    scored = rows[train_size:]
    pred = np.array([r["pred"] for r in scored])
    correct = pred == [r["actual"] for r in scored]
    changes = [a["assigned"] != b["assigned"]
               for a, b in zip(rows[train_size - 1:-1], scored, strict=True)]
    if assignment == "random_on_miss":
        np.testing.assert_array_equal(changes, ~correct)
    common = [codec.word_to_id[w] for w in (".", "the") if w in codec.word_to_id]
    other = ~np.isin([r["actual"] for r in scored], common)
    loss = np.mean([r["nll"] for r in scored])
    routing = routing_stats(rows, train_size)
    return dict(split=split, state_assignment=assignment, seed=seed, tokens=len(scored),
                hits=correct.sum(), accuracy=correct.mean(), top5=routing["top5"],
                mean_loss=loss, perplexity=np.exp(loss), confidence=routing["confidence"],
                distinct_predictions=len(set(pred)), common_predictions=np.isin(pred, common).sum(),
                other_tokens=other.sum(), other_hits=correct[other].sum(),
                assignment_changes=sum(changes), records=len({r["write"] for r in rows}),
                read_hits=sum(r["read"] >= 0 for r in scored), same_record=routing["same_record"],
                independent_match=routing["independent_match"],
                mean_read_weight=np.mean([r["obs_total"] for r in scored]))


def compare_assignments(codec, train, evaluation, split, seeds, settings):
    """Run both filters from scratch with matching tokens, seeds and decoder settings."""
    results = []
    for seed in seeds:
        for assignment in ("posterior", "random_on_miss"):
            config = dict(settings, state_assignment=assignment)
            _, rows = trace(codec, train, evaluation, seed, config)
            results.append(assignment_metrics(codec, rows, len(train), split, seed, assignment))
    return results


def random_radius_metrics(codec, rows, train_size, split, seed, state, observation):
    """Track both memory layers and count how often the filter predicts "the"."""
    metrics = assignment_metrics(codec, rows, train_size, split, seed, "random_on_miss")
    scored = rows[train_size:]
    weights = np.array([r["state_weight"] for r in scored])
    the_id = codec.word_to_id.get("the")
    return dict(state_distance=state, observation_distance=observation,
                state_hits=np.count_nonzero(weights > 0), mean_state_weight=weights.mean(),
                the_predictions=sum(r["pred"] == the_id for r in scored),
                the_hits=sum(r["pred"] == r["actual"] == the_id for r in scored), **metrics)


def random_radius_trials(codec, train, evaluation, split, seeds, settings, pairs):
    """Fit random-on-miss separately for each radius pair and seed.

    Changing a radius can change a word prediction, which changes subsequent
    masks. Replaying one filter's saved keys would therefore be invalid.
    """
    results = []
    for state, observation in pairs:
        config = dict(settings, state_assignment="random_on_miss",
                      state_distance=state, observation_distance=observation)
        for seed in seeds:
            _, rows = trace(codec, train, evaluation, seed, config)
            results.append(random_radius_metrics(codec, rows, len(train), split, seed, state, observation))
    return results


def select_random_radii(trials, reference=(96, 28)):
    """Select by pooled validation accuracy with two diagnostic alternatives.

    Break accuracy ties by lower loss, then prefer radii closest to the
    reference. Also find the lowest loss and the best accuracy on targets
    other than a period or "the". The latter only changes how hits are counted.
    """
    groups = defaultdict(list)
    for r in trials:
        if r["split"] == "validation" and r["state_assignment"] == "random_on_miss":
            groups[r["state_distance"], r["observation_distance"]].append(r)
    if not groups:
        raise ValueError("Supply random-on-miss validation results.")

    accuracy_scores, loss_scores, other_scores = {}, {}, {}
    for pair, runs in groups.items():
        tokens = sum(r["tokens"] for r in runs)
        loss = sum(r["mean_loss"] * r["tokens"] for r in runs) / tokens
        accuracy = sum(r["hits"] for r in runs) / tokens
        distance = sum(abs(a - b) for a, b in zip(pair, reference))
        accuracy_scores[pair] = (-accuracy, loss, distance, pair)
        loss_scores[pair] = (loss, -accuracy, distance, pair)
        other = sum(r["other_tokens"] for r in runs)
        if other:
            other_accuracy = sum(r["other_hits"] for r in runs) / other
            other_scores[pair] = (-other_accuracy, loss, distance, pair)

    choices = {"accuracy": min(accuracy_scores, key=accuracy_scores.get),
               "perplexity": min(loss_scores, key=loss_scores.get)}
    if other_scores:
        choices["other_accuracy"] = min(other_scores, key=other_scores.get)
    return choices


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
