import pytest

from wnnlib.codecs.SBWE import SBWE


@pytest.mark.parametrize("binary", [True, False])
def test_decode_round_trip_and_reload(tmp_path, binary):
    path = tmp_path / "vectors.txt"
    path.write_text("river 0 1 0\nbank 1 0 1\nshore 1 0 1\n")
    codec = SBWE()
    codec.load(path, binary=binary)
    river, bank = codec.encode_words(["RIVER", "bank"])
    assert codec.decode(river) == "river"
    assert codec.decode(bank.astype(bool)) == "bank"
    assert codec.decode([1, 0, 1]) == "bank"
    assert codec.decode([0, 0, 1]) is None

    path.write_text("new 1 0 1\n")
    codec.load(path, binary=True)
    assert codec.decode(bank) == "new"
    assert codec.decode(river) is None


def test_decode_invalid_input(tmp_path):
    codec = SBWE()
    with pytest.raises(ValueError, match="vocabulary"):
        codec.decode([1, 0])
    path = tmp_path / "vectors.txt"
    path.write_text("word 0.5 1\n")
    codec.load(path)
    for invalid in ([1], [[0, 1]], [0, 2], [0, 0.5]):
        with pytest.raises(ValueError):
            codec.decode(invalid)
    with pytest.raises(ValueError, match="binary vocabulary"):
        codec.decode([1, 1])


def test_sparse_scores_match_full_bernoulli_likelihood(tmp_path):
    import numpy as np
    from scipy.special import log_softmax

    path = tmp_path / "vectors.txt"
    path.write_text("one 1 0 1\ntwo 0 1 0\nother 1 0 1\n")
    codec = SBWE()
    codec.load(path, binary=True)
    matrix = codec.embedding_matrix
    assert matrix.nnz == 5 and matrix is codec.embedding_matrix
    assert codec.word_to_id == {"one": 0, "two": 1, "other": 2}
    p = np.array([0.1, 0.7, 0.8])
    odds = np.log(p) - np.log1p(-p)
    prior = np.log([0.2, 0.3, 0.5])
    dense = np.stack(list(codec.vectors.values())).astype(float)
    likelihood = dense @ np.log(p) + (1 - dense) @ np.log1p(-p)
    actual = codec.score_vocabulary(odds, temperature=2, log_prior=prior)
    np.testing.assert_allclose(actual, log_softmax((likelihood + prior) / 2))
    assert np.exp(actual).sum() == pytest.approx(1)
    assert np.isfinite(codec.score_vocabulary([1000, -1000, 1000])).all()

    path.write_text("new 0 1 1\n")
    codec.load(path)
    assert codec.words == ("new",)
    assert codec.embedding_matrix is not matrix
    assert codec.score_vocabulary(odds).tolist() == [0.0]


def test_nonbinary_vocabulary_cannot_be_scored(tmp_path):
    path = tmp_path / "vectors.txt"
    path.write_text("word 0 0.3 1\n")
    codec = SBWE()
    codec.load(path)
    with pytest.raises(ValueError, match="binary"):
        codec.score_vocabulary([0, 1, 2])
