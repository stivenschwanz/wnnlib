import numpy as np

from notebooks.l3mntp_diagnostics import (
    assignment_metrics, bigram_bit_priors, compare, compare_assignments, lexical_baselines,
    prior_trial, random_radius_trials, replay, select_prior, select_random_radii, trace,
)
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


def test_bigram_bit_prior_uses_past_continuations_only(tmp_path):
    path = tmp_path / "bits.txt"
    path.write_text("a 1 1 0 0\nb 1 0 1 0\nc 0 0 1 1\n")
    codec = SBWE()
    codec.load(path, binary=True)
    a, b, c = (codec.vectors[w].astype(float) for w in codec.words)
    means = np.array(list(bigram_bit_priors(codec, [0, 1, 0, 2, 1], 2, 1, 5)))
    np.testing.assert_allclose(means[0], 0.5)
    np.testing.assert_allclose(means[1], (a + 0.5) / 2)
    np.testing.assert_allclose(means[2], (a + b + 0.5) / 3)
    # The second 'a' has only one known continuation, 'b'. Do not count 'c' yet.
    global_mean = (2 * a + b + 0.5) / 4
    np.testing.assert_allclose(means[3], (b + 5 * global_mean) / 6)
    np.testing.assert_allclose(means[4], (2 * a + b + c + 0.5) / 5)
    np.testing.assert_allclose(means.sum(axis=1), 2)
    changed = list(bigram_bit_priors(codec, [0, 1, 0, 0], 2, 1, 5))
    np.testing.assert_array_equal(means[:4], changed)


def test_prior_comparison_rescores_the_same_evidence(tmp_path):
    path = tmp_path / "tiny.txt"
    path.write_text("a 1 1 0 0\nb 1 0 1 0\nc 0 0 1 1\nd 0 1 1 0\ne 0 1 0 1\nf 1 0 0 1\n")
    codec = SBWE()
    codec.load(path, binary=True)
    # A radius of 8 makes all keys use the same layer 2 record.
    settings = dict(cs=6, ps=2, az=2, dz=4, kappa_z=8, top_k=2, observation_distance=8,
                    temperature=2, prior_weight=1, forgetting_factor=0.5)
    train, evaluation = ["a", "b", "a"], ["c", "a", "b"]
    keys, rows = trace(codec, train, evaluation, 42, settings)
    args = (codec, settings, len(train), keys, rows)
    control = prior_trial(*args, "test", 42)
    candidate = prior_trial(*args, "test", 42, (1, 5))
    assert control["experiment"] == "A" and candidate["experiment"] == "C"
    assert candidate["repeated_bigrams"] == 1
    assert control["repeated_bigrams"] == candidate["repeated_bigrams"]
    result = replay(*args, "original", smoothing=(1, 5))
    assert (result["rank"] <= 5).mean() == candidate["top5"]
    a, b = (codec.vectors[w].astype(float) for w in ("a", "b"))
    counts = 1.25 * a + 0.5 * b
    mean = (b + 5 * (2 * a + b + 0.5) / 4) / 6
    odds = np.log(8 * mean + counts) - np.log(8 * (1 - mean) + 1.75 - counts)
    logp = codec.score_vocabulary(odds, temperature=2, log_prior=np.log1p([2, 1, 0, 0, 0, 0]))
    assert np.isclose(result["nll"][0], -logp[codec.word_to_id["c"]])
    assert result["pred"][0] == logp.argmax()
    # Replaying C cannot change the next replay of the original model.
    assert prior_trial(*args, "test", 42) == control


def test_selection_uses_validation_accuracy_then_loss():
    def row(split, strength, hits, loss):
        return dict(split=split, experiment="C", kappa_global=1, kappa_bigram=strength,
                    tokens=10, hits=hits, mean_loss=loss)

    rows = [row("validation", 1, 5, 2), row("validation", 5, 5, 1),
            row("validation", 25, 4, 0.1), row("test", 1, 10, 0.01)]
    assert select_prior(rows) == (1, 5)


def test_assignment_comparison_runs_both_policies_and_excludes_warmup(tmp_path):
    path = tmp_path / "tiny.txt"
    path.write_text("the 1 1 0 0\n. 1 0 1 0\na 0 0 1 1\nb 0 1 0 1\n")
    codec = SBWE()
    codec.load(path, binary=True)
    settings = dict(cs=8, ps=3, az=2, dz=4, top_k=2, observation_distance=11,
                    state_assignment="posterior", prior_weight=1)
    train = ["the"] * 3
    test = ["the", "a", "the", "."]
    report = compare_assignments(codec, train, test, "test", [42, 43], settings)
    assert settings["state_assignment"] == "posterior"
    assert [(r["seed"], r["state_assignment"]) for r in report] == [
        (seed, mode) for seed in (42, 43) for mode in ("posterior", "random_on_miss")
    ]
    for r in report:
        assert r["tokens"] == r["read_hits"] == 4
        assert r["records"] == r["same_record"] == 1
        assert r["hits"] == 2 and r["other_hits"] == 0
        assert r["top5"] == 1 and r["other_tokens"] == 1
        assert r["independent_match"] == 1
        assert r["mean_read_weight"] == 4.5
        assert r["perplexity"] == np.exp(r["mean_loss"])
        if r["state_assignment"] == "random_on_miss":
            assert r["assignment_changes"] == 2


def test_assignment_change_compares_all_active_indices_and_counts_misses(tmp_path):
    path = tmp_path / "tiny.txt"
    path.write_text("a 1 0\nb 0 1\n")
    codec = SBWE()
    codec.load(path, binary=True)
    rows = [
        dict(actual=0, write=0, assigned=(1, 2)),
        dict(actual=1, pred=0, write=1, read=-1, assigned=(1, 3), obs_total=0,
             rank=2, nll=2, confidence=0.8, state=1, state_mode=1),
        dict(actual=1, pred=1, write=1, read=1, assigned=(1, 3), obs_total=3,
             rank=1, nll=0.5, confidence=0.6, state=1, state_mode=1),
    ]
    r = assignment_metrics(codec, rows, 1, "test", 42, "random_on_miss")
    assert r["assignment_changes"] == 1
    assert r["same_record"] == r["accuracy"] == 0.5
    assert r["other_tokens"] == 2 and r["other_hits"] == 1
    assert r["records"] == 2 and r["read_hits"] == 1
    assert r["mean_read_weight"] == 1.5


def test_radius_trials_restart_and_match_the_random_filter(tmp_path):
    path = tmp_path / "tiny.txt"
    path.write_text("the 1 1 0 0\n. 1 0 1 0\na 0 0 1 1\nb 0 1 0 1\n")
    codec = SBWE()
    codec.load(path, binary=True)
    settings = dict(cs=8, ps=3, az=2, dz=4, state_distance=4, observation_distance=6,
                    state_assignment="posterior", prior_weight=1)
    args = (codec, ["the", "a", "the"], ["a", "the", "b", "."], "validation", [42], settings)
    trials = random_radius_trials(*args, [(0, 0), (4, 6)])
    expected = compare_assignments(*args)[1]
    assert {k: trials[1][k] for k in expected} == expected
    assert (trials[1]["state_distance"], trials[1]["observation_distance"]) == (4, 6)
    assert 0 <= trials[1]["state_hits"] <= trials[1]["tokens"]
    assert trials[1]["mean_state_weight"] >= 0
    assert 0 <= trials[1]["the_hits"] <= trials[1]["the_predictions"] <= trials[1]["common_predictions"]
    assert trials[1]["records"] == 1
    assert trials[0]["records"] > 1
    assert settings["state_assignment"] == "posterior" and settings["state_distance"] == 4


def test_radius_selection_is_pooled_and_uses_only_random_validation_rows():
    def run(s, o, n, hits, loss, other):
        return dict(split="validation", state_assignment="random_on_miss",
                    state_distance=s, observation_distance=o, tokens=n, hits=hits,
                    mean_loss=loss, other_tokens=n // 2, other_hits=other)

    best = run(96, 22, 100, 8, 5, 0)
    decoy = run(80, 30, 100, 40, 1, 20)
    rows = [
        run(4, 22, 100, 8, 5, 0), best, run(64, 26, 100, 8, 6, 1),
        run(96, 30, 100, 7, 3, 1), run(32, 28, 100, 6, 4, 3),
        run(80, 24, 10, 2, 6, 1), run(80, 24, 90, 2, 6, 0),
        dict(decoy, split="test"), dict(decoy, state_assignment="posterior"),
    ]
    assert select_random_radii(rows) == {
        "accuracy": (96, 22), "perplexity": (96, 30), "other_accuracy": (32, 28)
    }
