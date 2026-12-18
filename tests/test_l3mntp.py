import numpy as np
import pytest

from wnnlib.algos.L3MNTP import L3MNTP
from wnnlib.codecs.SBWE import SBWE


@pytest.fixture
def embeddings(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("one 1 1 0 0\ntwo 1 0 1 0\nthree 0 0 1 1\n<unk> 0 0 1 1\n")
    return path


def predictor(**kwargs):
    # A radius equal to the belief width forces one context for analytic tests.
    return L3MNTP(cs=6, ps=2, az=2, dz=4, observation_distance=8, **kwargs)


def test_forecast_precedes_learning_and_generalizes(embeddings):
    model = predictor(kappa_z=2, surprise_threshold=1, max_contexts=1)
    model.initialize(embeddings)
    first = model.handle("ONE")
    assert first.observed_id == 0
    assert first.log_probability == pytest.approx(-np.log(4))
    assert first.anomaly and first.score == pytest.approx(np.log(4))
    np.testing.assert_allclose(model.bit_probabilities, 0.5)
    second = model.handle("two")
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
    assert model.log_word_probabilities is None
    with pytest.raises(ValueError, match="width"):
        L3MNTP(az=2, dz=8).initialize(codec)
    with pytest.raises(ValueError, match="active bits"):
        L3MNTP(az=1, dz=4).initialize(codec)
    with pytest.raises(ValueError, match="word_counts"):
        predictor(prior_weight=1).initialize(codec)


def test_learn_reproduces_scored_history(embeddings):
    def run(score):
        np.random.seed(42)
        model = L3MNTP(cs=8, ps=3, az=2, dz=4, forgetting_factor=0.8, observation_distance=0)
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
    np.testing.assert_array_equal(warm.bs_n_n_1, online.bs_n_n_1)
    np.testing.assert_array_equal(warm.wnn_layer2.counts, online.wnn_layer2.counts)
    np.testing.assert_array_equal(warm.wnn_layer2.frequencies, online.wnn_layer2.frequencies)
    np.testing.assert_array_equal(warm.log_word_probabilities, online.log_word_probabilities)


@pytest.mark.parametrize("invalid", [
    {"az": 4, "dz": 4}, {"kappa_z": 0}, {"temperature": 0}, {"learning_rate": np.nan},
    {"forgetting_factor": 1.1}, {"prior_weight": -1}, {"max_contexts": 0}
])
def test_invalid_parameters(invalid):
    with pytest.raises(ValueError):
        L3MNTP(**invalid)
