import numpy as np
import pytest

from wnnlib.algos.L3MNTP import L3MNTP
from wnnlib.codecs.SBWE import SBWE
from wnnlib.utils.BitUtils import BitUtils


@pytest.fixture
def embeddings(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("one 1 1 0 0\ntwo 1 0 1 0\nthree 0 0 1 1\n<unk> 0 0 1 1\n")
    return path


def predictor(**kwargs):
    # A radius equal to the belief width forces one context for analytic tests.
    return L3MNTP(cs=6, ps=2, az=2, dz=4, observation_distance=8,
                   state_assignment="posterior", **kwargs)


def test_default_random_state_is_16_of_1024_and_drives_both_layers(embeddings):
    np.random.seed(42)
    model = L3MNTP(az=2, dz=4)
    model.initialize(embeddings)
    first = model.hidden_state
    assert first.shape == (1024,) and first.dtype == bool and first.sum() == 16
    assert not first.flags.writeable
    before = model._state_input()
    np.testing.assert_array_equal(BitUtils.unbelief(1024, 16, model.bs_n_n_1), first / 16)
    # Empty memory gives a four-way tie, broken in vocabulary order.
    result = model.handle("two")
    assert result.predicted_word == "one"
    assert not np.array_equal(first, model.hidden_state)
    assert model.hidden_state.sum() == 16
    assert result.assigned_states == tuple(np.flatnonzero(model.hidden_state))
    np.testing.assert_array_equal(model.responsibilities, model.hidden_state / 16)
    np.testing.assert_array_equal(model.state_totals, model.responsibilities)
    np.testing.assert_array_equal(BitUtils.unbelief(1024, 16, model.bs_n_n_1), model.responsibilities)
    np.testing.assert_array_equal(model.wnn_layer2.patterns[0], model.bs_n_n_1)
    for j in result.assigned_states:
        node = model.wnn_layer1.nodes[0, j]
        np.testing.assert_array_equal(node.input_patterns[0], before)
        assert node.output_values[0] == model.alpha_s_0[j] + 1 / 16


def test_random_state_changes_only_on_word_id_misses(embeddings):
    np.random.seed(31)
    model = L3MNTP(cs=8, ps=3, az=2, dz=4, observation_distance=11, prior_weight=1)
    model.initialize(embeddings, word_counts={"<unk>": 100})
    for word in ["<unk>", "three", "three", "<unk>"]:
        before = model.hidden_state
        previous_key = model.bs_n_n_1.copy()
        prediction = model.predict()
        assert prediction[0] == "<unk>"  # Same SBWE code as "three".
        assert model.predict() == prediction
        assert model.hidden_state is before
        result = model.handle(word)
        assert prediction[0] == result.predicted_word
        assert model.hidden_state.sum() == 3
        miss = word != prediction[0]
        assert np.array_equal(model.hidden_state, before) != miss
        assert np.array_equal(model.bs_n_n_1, previous_key) != miss
    # One read per token except the first (empty), and one write per token.
    assert model.wnn_layer2.frequencies[0] == 7


def test_random_assignments_are_independent_of_observations(embeddings):
    def run(seed, missed_word, counts):
        np.random.seed(seed)
        model = L3MNTP(cs=32, ps=4, az=2, dz=4, observation_distance=36,
                       context_decay=0.8, prior_weight=1)
        model.initialize(embeddings, word_counts=counts)
        states = [model.hidden_state]
        for _ in range(5):
            assert model.handle(missed_word).predicted_word == "one"
            states.append(model.hidden_state)
        return np.array(states)

    a = run(17, "two", {"one": 100000})
    b = run(17, "three", {"one": 100000, "two": 1})
    np.testing.assert_array_equal(a, b)
    assert np.all(a.sum(axis=1) == 4)
    assert np.all(np.any(a[1:] != a[:-1], axis=1))
    assert not np.array_equal(a[0], run(18, "two", {"one": 100000})[0])


def test_miss_always_changes_mask_even_with_two_possible_states(embeddings):
    model = L3MNTP(cs=2, ps=1, az=2, dz=4, observation_distance=3)
    model.initialize(embeddings)
    for _ in range(12):
        before = model.hidden_state
        predicted, _ = model.predict()
        model.learn("two" if predicted == "one" else "one")
        np.testing.assert_array_equal(model.hidden_state, ~before)


def test_hits_and_rejected_words_do_not_consume_random_assignments(embeddings):
    model = L3MNTP(cs=32, ps=4, az=2, dz=4, observation_distance=36)
    np.random.seed(12)
    model.initialize(embeddings)
    initial = model.hidden_state
    model.handle("three")  # First prediction is "one".
    replacement = model.hidden_state
    model.predict()

    np.random.seed(12)
    model.initialize(embeddings)
    assert model.predict()[0] == "one"
    with pytest.raises(ValueError, match="absent"):
        model.handle("absent")
    model.learn("ONE")
    np.testing.assert_array_equal(model.hidden_state, initial)
    model.handle("three")
    np.testing.assert_array_equal(model.hidden_state, replacement)


def test_forecast_precedes_learning_and_generalizes(embeddings):
    model = predictor(kappa_z=2, surprise_threshold=1, max_contexts=1)
    model.initialize(embeddings)
    assert model.recalled_context_weight is None
    first = model.handle("ONE")
    assert model.recalled_context_weight == 0
    assert first.observed_id == 0
    assert first.log_probability == pytest.approx(-np.log(4))
    assert first.anomaly and first.score == pytest.approx(np.log(4))
    np.testing.assert_allclose(model.bit_probabilities, 0.5)
    second = model.handle("two")
    assert model.recalled_context_weight == 1
    # Only "one" has been learned. Each shared bit multiplies likelihood by 4.
    np.testing.assert_allclose(model.bit_probabilities, np.array([2, 2, 1, 1]) / 3)
    np.testing.assert_allclose(np.exp(model.log_word_probabilities), np.array([16, 4, 1, 1]) / 22)
    assert second.predicted_word == "one"
    assert second.log_probability == pytest.approx(np.log(4 / 22))
    assert model.curr_sub_seq[:2] == (1, 0)
    for word in model.words:
        result = model.handle(word)
        assert result.observed_id == model.word_to_id[word]
        assert np.isfinite(result.log_probability)
        assert model.bit_probabilities.sum() == pytest.approx(model.az)
    assert model.wnn_layer2.size == 1 and model.n_1 == 6
    assert all(size > 0 for size in model.memory_size())


@pytest.mark.parametrize("radius, expected", [(0, 0.0), (12, 1.5)])
def test_recalled_state_weight_excludes_prior_and_current_token(embeddings, radius, expected):
    # The first key has an empty word context. Only the wide radius can
    # match it after the first word, while layer 2 always matches here.
    model = predictor(state_distance=radius, alpha_s=0.1, top_k=2, learning_rate=1.5)
    model.initialize(embeddings)
    assert model.recalled_state_weight is None
    assert model.recalled_state_weights is None
    model.learn("one")
    assert model.recalled_state_weight == 0
    first_weights = model.learning_rate * model.responsibilities
    model.handle("two")
    assert model.recalled_state_weight == pytest.approx(expected)
    np.testing.assert_allclose(model.recalled_state_weights, first_weights if radius else 0)
    assert model.recalled_context_weight == pytest.approx(1.5)
    model.initialize(embeddings)
    assert model.recalled_state_weight is None
    assert model.recalled_state_weights is None


@pytest.mark.parametrize("method", ["learn", "handle"])
def test_skip_initial_transition_only_skips_first_layer_write(embeddings, method):
    def start(keep):
        np.random.seed(42)
        model = predictor(state_distance=12, top_k=2, learn_initial_transition=keep)
        model.initialize(embeddings)
        model.predict()  # Forecasting alone does not advance the word history.
        getattr(model, method)("one")
        return model

    control, skip = start(True), start(False)
    assert control.n_1 == skip.n_1 == 1
    assert sum(node.num_valid_pairs for node in control.wnn_layer1.nodes.flat) == 2
    assert all(node.num_valid_pairs == 0 for node in skip.wnn_layer1.nodes.flat)
    assert skip.curr_sub_seq == control.curr_sub_seq
    for name in ("context_symbol", "state_counts", "state_totals", "responsibilities", "bs_n_n_1"):
        np.testing.assert_array_equal(getattr(skip, name), getattr(control, name))
    assert skip.wnn_layer2.size == control.wnn_layer2.size == 1
    np.testing.assert_array_equal(skip.wnn_layer2.counts[0], control.wnn_layer2.counts[0])

    skip.handle("two")
    assert skip.recalled_state_weight == 0
    assert skip.recalled_context_weight == 1
    skip.predict()
    assert skip.recalled_state_weight == pytest.approx(1)
    skip.initialize(embeddings)
    skip.learn("three")
    assert all(node.num_valid_pairs == 0 for node in skip.wnn_layer1.nodes.flat)


def test_initial_transition_requires_boolean():
    with pytest.raises(ValueError, match="learn_initial_transition"):
        predictor(learn_initial_transition="false")


def test_stable_ids_and_prior_for_duplicate_codes(embeddings):
    codec = SBWE()
    codec.load(embeddings, binary=True)
    model = predictor(prior_weight=1, temperature=2)
    model.initialize(codec, word_counts={"<unk>": 8})
    assert model.codec is codec
    vector, word_id = model.encode("<unk>")
    assert vector.dtype == bool and word_id == 3
    assert model.decode(vector) == "three"
    guess, probability = model.predict()
    assert guess == "<unk>" and probability == pytest.approx(3 / 6)
    assert model.n_1 == 0 and model.wnn_layer2.size == 0
    model.handle("three")
    model.handle("<unk>")
    assert model.curr_sub_seq[:2] == (3, 2)
    assert model.log_word_probabilities[3] - model.log_word_probabilities[2] == pytest.approx(np.log(3))


def test_reload_and_invalid_inputs(embeddings):
    codec = SBWE()
    codec.load(embeddings, binary=True)
    model = predictor()
    with pytest.raises(RuntimeError):
        model.predict()
    model.initialize(codec)
    model.learn("one")
    with pytest.raises(ValueError, match="absent"):
        model.handle("missing")
    with pytest.raises(TypeError):
        model.handle(["one"])
    assert model.n_1 == 1
    codec.load(embeddings, binary=True)
    with pytest.raises(RuntimeError):
        model.predict()
    model.initialize(codec)
    assert model.n_1 == model.wnn_layer2.size == 0
    assert model.j_n_1 is None
    assert model.responsibilities is None
    assert not model.context_symbol.any() and not model.context_frequencies.any()
    assert model.curr_sub_seq == (None,) * model.sub_seq_len
    assert not model.state_counts.any() and not model.state_totals.any()
    assert model.log_word_probabilities is None
    with pytest.raises(ValueError, match="width"):
        L3MNTP(az=2, dz=8).initialize(codec)
    with pytest.raises(ValueError, match="active bits"):
        L3MNTP(az=1, dz=4).initialize(codec)
    with pytest.raises(ValueError, match="word_counts"):
        predictor(prior_weight=1).initialize(codec)


@pytest.mark.parametrize("assignment", ["posterior", "random_on_miss"])
@pytest.mark.parametrize("top_k,decay", [(1, 0), (3, 0.8), (8, 1)])
def test_learn_reproduces_scored_history(embeddings, top_k, decay, assignment):
    def run(score):
        np.random.seed(42)
        model = L3MNTP(cs=8, ps=3, az=2, dz=4, forgetting_factor=0.8,
                       observation_distance=0, top_k=top_k, context_decay=decay,
                       state_assignment=assignment)
        model.initialize(embeddings)
        for word in ["one", "two", "one", "three", "one", "one"]:
            if score:
                model.handle(word)
            else:
                model.learn(word)
                assert model.log_word_probabilities is None
        model.predict()
        return model

    warm, online = run(False), run(True)
    np.testing.assert_array_equal(warm.context_symbol, online.context_symbol)
    np.testing.assert_array_equal(warm.context_frequencies, online.context_frequencies)
    np.testing.assert_array_equal(warm.bs_n_n_1, online.bs_n_n_1)
    np.testing.assert_array_equal(warm.responsibilities, online.responsibilities)
    np.testing.assert_array_equal(warm.state_counts, online.state_counts)
    np.testing.assert_array_equal(warm.state_totals, online.state_totals)
    np.testing.assert_array_equal(warm.wnn_layer2.counts, online.wnn_layer2.counts)
    np.testing.assert_array_equal(warm.wnn_layer2.frequencies, online.wnn_layer2.frequencies)
    np.testing.assert_array_equal(warm.log_word_probabilities, online.log_word_probabilities)


@pytest.mark.parametrize("decay", [0, 0.6, 0.8, 1])
def test_context_frequencies_match_finite_window(embeddings, decay):
    model = predictor(context_decay=decay, sub_seq_len=3)
    model.initialize(embeddings)
    history = []
    for word in ["one", "one", "three", "two", "three", "three"]:
        model.learn(word)
        history = [model.codec.vectors[word]] + history[:2]
        expected = np.average(history, axis=0, weights=decay ** np.arange(len(history)))
        np.testing.assert_allclose(model.context_frequencies, expected)
        np.testing.assert_array_equal(model.z_n, history[0])
        assert model.context_symbol.dtype == bool
        assert model.context_symbol.sum() == model.az
        if decay == 0:
            np.testing.assert_array_equal(model.context_symbol, history[0])
        if model.n_1 == 3:
            # Two older "one" embeddings outweigh the latest "three" iff
            # decay + decay**2 > 1. The actual observation remains "three".
            winner = "one" if decay + decay**2 > 1 else "three"
            np.testing.assert_array_equal(model.context_symbol, model.codec.vectors[winner])
    assert model.context_frequencies[1] == 0  # "one" expired entirely.


def test_symbol_ties_favor_recent_bits_then_lower_indices(embeddings):
    model = predictor(context_decay=1, symbol_bits=3, top_k=2)
    model.initialize(embeddings)
    model.learn("one")
    # There are only two positive frequencies during warm-up.
    np.testing.assert_array_equal(model.context_symbol, [1, 1, 0, 0])
    model.learn("three")
    np.testing.assert_allclose(model.context_frequencies, 0.5)
    np.testing.assert_array_equal(model.context_symbol, [1, 0, 1, 1])
    assert np.count_nonzero(model.responsibilities) == 2


def test_context_advances_only_after_learning_the_forecast_key(embeddings, monkeypatch):
    model = predictor(context_decay=0.8, sub_seq_len=3, state_distance=0)
    model.initialize(embeddings)
    recalled, learned = [], []

    def recall(key):
        recalled.append(key.copy())
        return np.ones((1, model.cs))

    monkeypatch.setattr(model.wnn_layer1, "recall", recall)
    monkeypatch.setattr(model.wnn_layer1, "learn", lambda key, _: learned.append(key.copy()))
    for word in ["one", "one", "three"]:
        model.learn(word)
    np.testing.assert_array_equal(model.context_symbol, [1, 1, 0, 0])
    np.testing.assert_array_equal(model.z_n, [0, 0, 1, 1])
    before = model._state_input()
    model.predict()
    np.testing.assert_array_equal(model._state_input(), before)
    assert model.curr_sub_seq == (2, 0, 0)
    model.handle("three")
    np.testing.assert_array_equal(recalled[-1], before)
    np.testing.assert_array_equal(learned[-1], before)
    np.testing.assert_array_equal(before[:model.dz], [1, 1, 0, 0])
    np.testing.assert_array_equal(model._state_input()[:model.dz], [0, 0, 1, 1])
    np.testing.assert_array_equal(model.wnn_layer2.counts[0], [2, 2, 2, 2])


@pytest.mark.parametrize("kwargs", [{}, {"context_decay": 0.8, "sub_seq_len": 1}])
def test_latest_embedding_context(embeddings, kwargs):
    model = predictor(**kwargs)
    model.initialize(embeddings)
    for word in ["one", "one", "three"]:
        model.handle(word)
        np.testing.assert_array_equal(model._state_input()[:model.dz], model.codec.vectors[word])


@pytest.mark.parametrize("weight,expected", [(0, 1), (0.5, 1), (1, 0)])
def test_map_balances_transition_prior_and_full_bit_likelihood(embeddings, weight, expected):
    model = predictor(kappa_z=2, likelihood_weight=weight)
    model.initialize(embeddings)
    model.learn("one")
    assert model.j_n_1 == 0  # Identical priors and no evidence.
    prior = np.array([1, 2, 1, 1, 1, 1])
    # The full likelihood ratio is (4/3)^4 > 2. Using only the active
    # bits would give (4/3)^2 < 2 and incorrectly choose state 1 at weight 1.
    assert model.select_hidden_state(model.codec.vectors["one"], prior) == expected
    assert model.select_hidden_state(model.codec.vectors["three"], prior) == 1
    assert model.state_totals.sum() == 1
    assert model.n_1 == 1


def test_state_learning_uses_one_recall_and_pre_update_counts(embeddings, monkeypatch):
    model = predictor(kappa_z=2, learning_rate=2, forgetting_factor=0.5)
    model.initialize(embeddings)
    recalls = []

    def recall(pattern):
        recalls.append(pattern.copy())
        return np.ones((1, model.cs))

    monkeypatch.setattr(model.wnn_layer1, "recall", recall)
    assert model.handle("one").assigned_state == 0
    assert model.handle("three").assigned_state == 1
    assert model.handle("one").assigned_state == 0
    assert len(recalls) == 3
    np.testing.assert_array_equal(model.state_totals, [3, 2, 0, 0, 0, 0])
    np.testing.assert_array_equal(model.state_counts[0], [3, 3, 0, 0])
    np.testing.assert_array_equal(model.state_counts[1], [0, 0, 2, 2])
    np.testing.assert_array_equal(model.state_counts.sum(axis=1), model.az * model.state_totals)
    model.predict()
    assert model.n_1 == 3 and model.state_totals.sum() == 5


def test_training_bit_rates_are_smoothed_and_separate_from_decoding(embeddings):
    model = predictor(kappa_z=10, kappa_state=4)
    model.initialize(embeddings, word_counts={"one": 2, "two": 1})
    # Three training words plus one pseudo-observation with mean 0.5.
    np.testing.assert_allclose(model.state_alpha_0, [3.5, 2.5, 1.5, 0.5])
    np.testing.assert_allclose(model.state_beta_0, [0.5, 1.5, 2.5, 3.5])
    assert not model.state_totals.any()
    model.predict()
    np.testing.assert_allclose(model.bit_probabilities, 0.5)
    np.testing.assert_allclose(np.exp(model.log_word_probabilities), 0.25)
    model.initialize(embeddings)
    np.testing.assert_allclose(model.state_alpha_0, 2)
    np.testing.assert_allclose(model.state_beta_0, 2)


@pytest.mark.parametrize("top_k,temperature", [(1, 1), (2, 0.5), (4, 2), (6, 1)])
def test_assignment_matches_direct_posterior_with_unequal_state_totals(embeddings, top_k, temperature):
    model = predictor(kappa_state=3, likelihood_weight=0.7,
                      top_k=top_k, state_temperature=temperature)
    model.initialize(embeddings, word_counts={"one": 4, "two": 2})
    rng = np.random.default_rng(42)
    model.state_totals[:] = [0, 2, 3, 5, 7, 11]
    for i, total in enumerate(model.state_totals):
        model.state_counts[i] = rng.choice(list(model.codec.vectors.values()), size=int(total)).sum(axis=0)
    p = (model.state_alpha_0 + model.state_counts) / (model.kappa_state + model.state_totals[:, None])
    for vector in model.codec.vectors.values():
        likelihood = np.prod(np.where(vector, p, 1 - p), axis=1)
        prior = rng.uniform(0.1, 1, model.cs)
        posterior = prior / prior.sum() * likelihood**model.likelihood_weight
        assert model.select_hidden_state(vector, prior) == posterior.argmax()
        posterior[np.argsort(posterior)[:-top_k]] = 0
        expected = posterior ** (1 / temperature)
        actual = model.state_responsibilities(vector, prior)
        np.testing.assert_allclose(actual, expected / expected.sum())
        assert np.count_nonzero(actual) == top_k
        assert model.responsibilities is None


@pytest.mark.parametrize("top_k", [1, 2])
def test_assignment_changes_without_leaking_the_target_into_prediction(embeddings, top_k):
    def run(word):
        np.random.seed(13)
        model = predictor(kappa_z=2, state_distance=0, top_k=top_k)
        model.initialize(embeddings)
        model.learn("one")
        result = model.handle(word)
        return result, model.log_word_probabilities

    same, same_probs = run("one")
    other, other_probs = run("three")
    assert same.assigned_state != other.assigned_state
    assert same.predicted_state == other.predicted_state
    np.testing.assert_array_equal(same_probs, other_probs)


def test_soft_update_conserves_weight_and_discounts_by_responsibility(embeddings, monkeypatch):
    model = predictor(top_k=2, state_temperature=2, likelihood_weight=0,
                      learning_rate=2, forgetting_factor=0.25)
    model.initialize(embeddings)
    priors = np.array([[9, 4, 1, 1, 1, 1], [4, 1, 4, 1, 1, 1]], dtype=float)
    updates = []
    monkeypatch.setattr(model.wnn_layer1, "recall", lambda _: priors[[len(updates)]])
    monkeypatch.setattr(model.wnn_layer1, "learn", lambda _, alpha: updates.append(alpha.copy()))

    first = model.handle("one")
    assert first.assigned_state == 0
    np.testing.assert_allclose(model.responsibilities, [0.6, 0.4, 0, 0, 0, 0])
    np.testing.assert_allclose(updates[0], priors[0] + 2 * model.responsibilities)
    np.testing.assert_allclose(model.state_totals, [1.2, 0.8, 0, 0, 0, 0])

    model.learn("three")
    np.testing.assert_allclose(model.responsibilities, [0.5, 0, 0.5, 0, 0, 0])
    np.testing.assert_allclose(updates[1], priors[1] + 2 * model.responsibilities)
    # State 0 retains sqrt(0.25) of its previous evidence. State 1 is untouched.
    np.testing.assert_allclose(model.state_totals, [1.6, 0.8, 1, 0, 0, 0])
    np.testing.assert_allclose(model.state_counts[:3], [[0.6, 0.6, 1, 1],
                                                       [0.8, 0.8, 0, 0],
                                                       [0, 0, 1, 1]])
    # The shared belief memory receives exactly one full update per word.
    assert model.wnn_layer2.size == 1
    assert model.wnn_layer2.totals[0] == pytest.approx(2.5)
    np.testing.assert_allclose(model.wnn_layer2.counts[0], [0.5, 0.5, 2, 2])
    assert model.bs_n_n_1.sum() == model.ps


def test_soft_cutoff_ties_are_seeded_and_repeatable(embeddings):
    def tied_states(seed):
        np.random.seed(seed)
        model = predictor(top_k=3)
        model.initialize(embeddings)
        vector, _ = model.encode("one")
        r = model.state_responsibilities(vector, np.ones(model.cs))
        active = np.flatnonzero(r)
        assert len(active) == 3
        np.testing.assert_allclose(r[active], 1 / 3)
        result = model.handle("one")
        assert result.assigned_state == active[0]
        np.testing.assert_array_equal(r, model.responsibilities)
        return tuple(active)

    assert tied_states(42) == tied_states(42)
    assert len({tied_states(seed) for seed in range(5)}) > 1


def test_cold_softmax_is_finite_for_extreme_prior_ratios(embeddings):
    model = predictor(top_k=6, state_temperature=1e-308, likelihood_weight=0)
    model.initialize(embeddings)
    prior = [1e-300, 1, 2, 3, 4, 1e300]
    r = model.state_responsibilities(model.encode("one")[0], prior)
    np.testing.assert_array_equal(r, [0, 0, 0, 0, 0, 1])


@pytest.mark.parametrize("invalid", [
    {"az": 4, "dz": 4}, {"kappa_z": 0}, {"temperature": 0}, {"learning_rate": np.nan},
    {"forgetting_factor": 1.1}, {"prior_weight": -1}, {"max_contexts": 0},
    {"likelihood_weight": -1}, {"likelihood_weight": np.inf}, {"likelihood_weight": np.nan},
    {"kappa_state": 0}, {"kappa_state": np.inf},
    {"top_k": 0}, {"top_k": 1025}, {"top_k": 2.5}, {"top_k": True},
    {"state_assignment": "invalid"},
    {"cs": 16}, {"ps": True}, {"ps": 1.5},
    {"state_temperature": 0}, {"state_temperature": np.nan}, {"state_temperature": np.inf},
    {"sub_seq_len": 0}, {"sub_seq_len": 2.5}, {"sub_seq_len": True},
    {"context_decay": -0.1}, {"context_decay": 1.1}, {"context_decay": np.nan},
    {"symbol_bits": 0}, {"symbol_bits": 1025}, {"symbol_bits": 2.5}, {"symbol_bits": True},
])
def test_invalid_parameters(invalid):
    with pytest.raises(ValueError):
        L3MNTP(**invalid)
