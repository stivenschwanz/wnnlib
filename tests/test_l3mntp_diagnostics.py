import numpy as np

from notebooks.l3mntp_diagnostics import compare, lexical_baselines, replay, trace
from wnnlib.codecs.SBWE import SBWE


def test_replay_scores_before_learning_and_matches_model(tmp_path):
    path = tmp_path / "tiny.txt"
    path.write_text("the 1 1 0 0\n. 1 0 1 0\na 0 0 1 1\nb 0 1 0 1\n")
    codec = SBWE()
    codec.load(path, binary=True)
    settings = dict(cs=6, ps=2, az=2, dz=4, alpha_s=0.1, kappa_z=8, top_k=2,
                    observation_distance=2, state_distance=4, temperature=2,
                    forgetting_factor=0.99, prior_weight=1, context_decay=0.8)
    train = ["the", "a", "the", "a", "the"]
    test = ["a", "b", "the", "."] * 9
    keys, rows = trace(codec, train, test, 42, settings)
    assert rows[0]["read"] == -1 and rows[0]["write"] == 0
    scores = replay(codec, settings, len(train), keys, rows, "original")
    np.testing.assert_allclose(scores["nll"], [r["nll"] for r in rows[len(train):]])
    direct = replay(codec, settings, len(train), keys, rows, "previous_word")
    # "the a" was seen during training. "a b" and "b the" are new.
    assert direct["present"][:3].tolist() == [True, False, False]
    assert direct["mode"][:3].tolist() == [2, 0, 0]
    report = compare(codec, train, test, "test", [42, 43], settings)
    assert len(report) == 10
    assert all(0 <= r["hits"] <= len(test) and np.isfinite(r["perplexity"]) for r in report)
    assert [r["records"] for r in report if r["model"] == "pooled"] == [1]


def test_interpolated_baselines_only_use_past_tokens():
    # A different first target must not affect the first prediction.
    a, seen = lexical_baselines([0, 1, 0, 1, 2], 3, 3)
    b, _ = lexical_baselines([0, 1, 0, 2, 2], 3, 3)
    assert seen.tolist() == [True, False]
    for method in a:
        assert a[method]["pred"][0] == b[method]["pred"][0]
    assert np.isclose(np.exp(-a["unigram"]["nll"][0]), 1 / 3)
    assert np.isclose(np.exp(-a["bigram"]["nll"][0]), (1 + 5 / 3) / 6)
