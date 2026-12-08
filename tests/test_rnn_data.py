import numpy as np
import pytest

import rnn_data
from rnn_data import PAD_ID, UNK_ID, Vocab, choose_max_len, glove_matrix, pad, prepare


def test_vocab_reserves_pad_and_unk():
    v = Vocab(["fever cough", "fever"])
    assert v.itos[PAD_ID] == "<pad>" and v.itos[UNK_ID] == "<unk>"
    assert v.itos[2] == "fever"  # most frequent word comes first
    assert len(v) == 4


def test_vocab_is_deterministic_on_ties():
    assert Vocab(["b a c"]).itos == Vocab(["c b a"]).itos


def test_unknown_words_map_to_unk():
    v = Vocab(["fever cough"])
    assert v.encode("fever rash") == [v.stoi["fever"], UNK_ID]


def test_min_freq_drops_rare_words():
    v = Vocab(["fever fever rash"], min_freq=2)
    assert "fever" in v.stoi and "rash" not in v.stoi


def test_encode_handles_missing_text():
    assert Vocab(["fever"]).encode(float("nan")) == []


def test_pad_truncates_pads_and_keeps_lengths_positive():
    ids, lengths = pad([[5, 6, 7, 8], [5], []], max_len=3)
    assert ids.dtype == np.int64 and ids.shape == (3, 3)
    assert ids.tolist() == [[5, 6, 7], [5, PAD_ID, PAD_ID], [PAD_ID] * 3]
    assert lengths.tolist() == [3, 1, 1]  # empty text -> length 1, never 0


def test_choose_max_len_uses_percentile():
    texts = ["w " * n for n in range(1, 101)]  # lengths 1..100
    assert choose_max_len(texts, percentile=95) == 96
    assert choose_max_len([]) == 1


def test_prepare_shapes_and_split(processed):
    data = prepare(data_dir=processed)
    n_train, n_val, n_test = (len(data[s]["labels"]) for s in ("train", "val", "test"))
    assert n_train + n_val == 32 and n_test == 8  # 40 rows, 80/20 then 15% of train for val
    assert n_val >= 4  # stratified: at least one per class
    for s in ("train", "val", "test"):
        assert data[s]["ids"].shape == (len(data[s]["labels"]), data["max_len"])
        assert (data[s]["lengths"] >= 1).all()
    assert data["num_classes"] == 4


def test_vocab_built_from_train_only(processed):
    data = prepare(data_dir=processed)
    train_ids = set(np.unique(data["train"]["ids"]))
    assert UNK_ID not in train_ids  # every training word is in the vocab


def test_prepare_is_deterministic(processed):
    a, b = prepare(data_dir=processed), prepare(data_dir=processed)
    for s in ("train", "val", "test"):
        np.testing.assert_array_equal(a[s]["ids"], b[s]["ids"])
        np.testing.assert_array_equal(a[s]["labels"], b[s]["labels"])


def test_missing_split_gives_clear_error(tmp_path):
    with pytest.raises(SystemExit, match="preprocess.py"):
        prepare(data_dir=tmp_path)


def test_glove_matrix(tmp_path):
    glove = tmp_path / "glove.txt"
    glove.write_text("fever 1 2 3\ncough 4 5 6\nzebra 7 8 9\n", encoding="utf-8")
    v = Vocab(["fever cough rash"])
    m, coverage = glove_matrix(v, glove, dim=3)
    assert m.shape == (len(v), 3)
    assert (m[PAD_ID] == 0).all()
    assert m[v.stoi["fever"]].tolist() == [1, 2, 3]
    assert m[v.stoi["cough"]].tolist() == [4, 5, 6]
    assert coverage == pytest.approx(2 / 3)


def test_make_loaders_batches(processed):
    torch = pytest.importorskip("torch")
    data = prepare(data_dir=processed)
    loaders = rnn_data.make_loaders(data, batch_size=5)
    ids, lengths, labels = next(iter(loaders["train"]))
    assert ids.dtype == torch.int64 and ids.shape == (5, data["max_len"])
    assert lengths.shape == (5,) and labels.shape == (5,)
