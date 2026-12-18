import numpy as np
import pytest

from wnnlib.algos.SlotL3MNTP import SlotL3MNTP
from wnnlib.codecs.SBWE import SBWE


@pytest.fixture
def embeddings(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("one 1 1 1 1 0 0 0 0\ntwo 0 0 0 0 1 1 1 1\nthree 1 0 1 0 1 0 1 0\n")
    return path


def test_token_stream(embeddings):
    model = SlotL3MNTP(8, 2, 1, 4, 1, 2, 8, 1, 1)
    model.initialize(embeddings)
    assert model.handle("ONE")[2] is None
    pattern, index = model.encode("one")
    assert pattern.dtype == bool
    assert index == 0
    assert model.decode(pattern) == "one"
    with pytest.raises(ValueError, match="absent"):
        model.handle("unknown")
    assert model.n_1 == model.z_counter == 1
    for token in ["two", "three"]:
        _, _, predicted, _, observed, _ = model.handle(token)
        assert predicted != token
        assert model.decode(model.wnn_layer0.get_pattern_by_index(observed)) == token


def test_preloaded_codec_and_reset(embeddings):
    codec = SBWE()
    codec.load(embeddings, binary=True)
    model = SlotL3MNTP(8, 2, 1, 4, 1, 3, 8, 1, 1)
    model.initialize(codec)
    assert model.codec is codec
    model.handle("two")
    model.initialize(codec)
    assert model.decode(codec.vectors["two"]) is None
    assert model.n_1 == model.z_counter == 0
    with pytest.raises(ValueError, match="width"):
        SlotL3MNTP(8, 2, 1, 4, 1, 3, 16, 1, 1).initialize(codec)
