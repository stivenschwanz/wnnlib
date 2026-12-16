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
