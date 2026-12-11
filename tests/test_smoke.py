import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets.synthetic import build_dataset, CLASSES
from feature_extraction.features import feature_vector, log_mel, embedding_from_waveform
from preprocessing.audio import preprocess
from training.train_cnn import grouped_split
from search_engine.index import AcousticIndex


def test_pipeline_shapes():
    X, y, g = build_dataset(30, seed=1)
    w = preprocess(X[0], 22050)
    assert w.shape == (44100,)
    lm = log_mel(w)
    assert lm.shape[0] == 64 and lm.shape[1] > 10
    fv = feature_vector(w)
    assert fv.shape == (179,) and np.all(np.isfinite(fv))


def test_grouped_split_no_leakage():
    X, y, g = build_dataset(30, seed=1)
    (_, _), (_, _), (_, _), (tr, va, te) = grouped_split(X, y, g, seed=1)
    s_tr, s_va, s_te = set(g[tr]), set(g[va]), set(g[te])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)


def test_search_retrieves_same_class():
    X, y, _ = build_dataset(30, seed=3)
    E = np.stack([embedding_from_waveform(x) for x in X])
    meta = [{"label": CLASSES[int(t)]} for t in y]
    idx = AcousticIndex().build(E, meta)
    res = idx.search(E[0], top_k=5)
    assert res[0]["label"] == CLASSES[int(y[0])]  # self-match sanity
    assert all("score" in r for r in res)
