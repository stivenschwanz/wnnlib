import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from notebooks.l3mntp_inspector import capture, render_html
from wnnlib.algos.L3MNTP import L3MNTP


def embedded_run(html):
    payload = html.split('<script id="trace" type="application/octet-stream">')[1].split("</script>")[0]
    return json.loads(gzip.decompress(base64.b64decode(payload)))


def test_offline_example_has_consistent_steps():
    page = Path(__file__).resolve().parents[1] / "notebooks" / "l3mntp_filter.html"
    run = embedded_run(page.read_text(encoding="utf-8"))
    steps = run["steps"]
    assert [s["iteration"] for s in steps] == list(range(1001, 1033))
    for previous, current in zip(steps, steps[1:]):
        assert previous["after"] == current["before"]
        assert previous["totals_after"] == current["totals_before"]
    for step in steps:
        assert len(step["pi"]) == run["config"]["cs"]
        assert sum(step["responsibilities"]) == pytest.approx(1)
        assert step["scores"][0]["id"] == step["predicted_id"]
        observed, = [row for row in step["scores"] if row["id"] == step["observed_id"]]
        assert observed["logp"] == step["log_probability"]
    assert steps[7]["read"]["index"] == steps[7]["write"]["index"] == 17
    assert (steps[8]["read"]["index"], steps[8]["write"]["index"]) == (7, 17)


@pytest.fixture
def build(tmp_path):
    path = tmp_path / "tiny.txt"
    path.write_text("the 1 1 0 0\na 1 0 1 0\nb 0 0 1 1\n<unk> 0 0 1 1\n")

    def initialized(radius=8, assignment="random_on_miss"):
        np.random.seed(42)
        model = L3MNTP(cs=6, ps=2, az=2, dz=4, top_k=2, kappa_z=2,
                      alpha_s=0.3, context_decay=0.8, forgetting_factor=0.95,
                      state_distance=5, observation_distance=radius, max_contexts=1,
                      learn_initial_transition=False, state_assignment=assignment)
        model.initialize(path)
        return model

    return initialized


@pytest.mark.parametrize("radius", [0, 8])
@pytest.mark.parametrize("assignment", ["posterior", "random_on_miss"])
def test_matches_handle_and_preserves_random_stream(build, radius, assignment):
    tokens = ["THE", "a", "b", "<unk>"] * 4
    direct = build(radius, assignment)
    expected = [direct.handle(word) for word in tokens]
    next_random = np.random.random(12)

    traced = build(radius, assignment)
    steps = capture(traced, iter(tokens), top_n=2)["steps"]
    np.testing.assert_array_equal(np.random.random(12), next_random)
    for i, (s, result) in enumerate(zip(steps, expected, strict=True)):
        assert s["iteration"] == i + 1
        assert s["predicted_word"] == result.predicted_word
        assert s["predicted_state"] == result.predicted_state
        assert s["assigned_state"] == result.assigned_state
        assert s["assigned_states"] == list(result.assigned_states)
        if assignment == "random_on_miss":
            assert s["after"]["hidden_state"] == s["assigned_states"]
            assert s["assigned_states"] == np.flatnonzero(s["write"]["draws"]).tolist()
            assert (s["before"]["hidden_state"] == s["after"]["hidden_state"]) == (
                result.predicted_id == result.observed_id
            )
        assert s["log_probability"] == result.log_probability
        assert s["transition_learned"] == (i > 0)
        if i:
            assert s["before"] == steps[i-1]["after"]
            assert s["totals_before"] == steps[i-1]["totals_after"]
        for event in (s["read"], s["write"]):
            assert sum(event["draws"]) == len(event["key"]) == 2
            assert np.repeat(np.arange(6), event["draws"]).tolist() == [
                k-j for j, k in enumerate(event["key"])
            ]
        assert s["after"]["belief"] == s["write"]["key"]
        np.testing.assert_allclose(s["alpha_after"],
                                   np.add(s["alpha_before"], s["responsibilities"]))
        np.testing.assert_allclose(s["bit_probabilities"],
                                   (1 + np.array(s["read"]["counts"])) / (2 + s["read"]["total"]))

    for name in ("state_totals", "state_counts", "context_symbol", "context_frequencies",
                 "bs_n_n_1", "log_word_probabilities"):
        np.testing.assert_array_equal(getattr(traced, name), getattr(direct, name))
    for name in ("patterns", "frequencies", "counts", "totals"):
        np.testing.assert_array_equal(getattr(traced.wnn_layer2, name), getattr(direct.wnn_layer2, name))
    for a, b in zip(traced.wnn_layer1.nodes.flat, direct.wnn_layer1.nodes.flat, strict=True):
        np.testing.assert_array_equal(a.input_frequencies, b.input_frequencies)
        np.testing.assert_array_equal(a.output_values, b.output_values)
    assert steps[0]["read"]["index"] is None
    assert steps[0]["write"]["action"] == "create"
    if radius == 0:
        assert any(s["write"]["action"] == "replace" for s in steps)
    else:
        assert steps[1]["read"]["counts"] == steps[0]["write"]["counts_after"]
        assert steps[1]["write"]["total_after"] == 1.95
        assert steps[1]["read"]["total"] == 1


def test_capture_consumes_pending_prediction_once(build):
    model = build()
    model.handle("the")
    predicted, _ = model.predict()
    trace = capture(model, [predicted])
    step, = trace["steps"]
    assert trace["config"]["state_assignment"] == "random_on_miss"
    assert step["read"]["total"] == 1
    assert step["predicted_word"] == predicted
    assert step["before"]["hidden_state"] == step["after"]["hidden_state"]
    assert model.wnn_layer2.frequencies[0] == 3  # Two writes and one matched read.


def test_snapshot_warm_start_tie_order_and_export(build):
    model = build()
    model.learn("the")
    trace = capture(model, ["<unk>"], top_n=1, label="</script><script>unsafe()</script>")
    s, = trace["steps"]
    assert s["iteration"] == 2 and s["before"]["words"] == ["the"]
    assert [(row["rank"], row["word"]) for row in s["scores"]] == [(1, "the"), (4, "<unk>")]
    for i, counts in s["state_counts"].items():
        assert counts["after"] == model.state_counts[int(i)].tolist()
    html = render_html(trace)
    assert trace["label"] not in html
    assert embedded_run(html) == trace


def test_error_restores_observers(build):
    model = build()
    for invalid in ([], ["absent"]):
        with pytest.raises(ValueError):
            capture(model, invalid)
    assert model.n_1 == 0
    assert "_match" not in vars(model.wnn_layer2)
    assert "state_responsibilities" not in vars(model)
    assert model.handle("the").observed_id == 0
