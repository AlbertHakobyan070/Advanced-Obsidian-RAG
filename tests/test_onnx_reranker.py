"""ONNX cross-encoder backend (0.33, opt-in: retrieval.cross_encoder_backend: onnx).

A fake session and a fake tokenizer stand in for onnxruntime and transformers:
nothing is downloaded and no model loads. The real ONNX files are checked by a
smoke run against the torch CrossEncoder, not here.
"""
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.retrieval import onnx_reranker
from src.retrieval.onnx_reranker import OnnxCrossEncoder
from src.retrieval.reranker import Reranker, RerankerExecutionError
from src.retrieval.retriever import RetrievedDoc
from src.utils.config_loader import Config

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = "torch.nn.modules.linear.Identity"


def cfg_of(retrieval):
    return Config({"retrieval": retrieval}, ROOT)


def docs(*texts):
    return [RetrievedDoc(id=f"d{i}", text=t, metadata={}) for i, t in enumerate(texts)]


class FakeTokenizer:
    """One token per pair: the number after the passage's '#', so the session's
    logit names the pair it scored. Records every call."""

    def __init__(self):
        self.calls = []

    def __call__(self, qs, ps, **kwargs):
        self.calls.append({"qs": list(qs), "ps": list(ps), **kwargs})
        ids = np.array([[int(p.rsplit("#", 1)[1])] for p in ps], dtype=np.int64)
        return {"input_ids": ids, "attention_mask": np.ones_like(ids),
                "token_type_ids": np.zeros_like(ids)}


class FakeSession:
    """Declares `inputs`; returns each row's token as its logit, shape (n, 1)."""

    def __init__(self, inputs):
        self.inputs, self.feeds = inputs, []

    def get_inputs(self):
        return [types.SimpleNamespace(name=n) for n in self.inputs]

    def run(self, output_names, feed):
        self.feeds.append(feed)
        return [feed["input_ids"][:, :1].astype(np.float32)]


def fake_sentence_transformers(monkeypatch, cross_encoder):
    st = types.ModuleType("sentence_transformers")
    st.CrossEncoder = cross_encoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", st)


@pytest.fixture
def fake_onnx(monkeypatch):
    """Replaces the config, the download, the tokenizer and the session; records how each
    was asked for. The config is ms-marco MiniLM's: one label, Identity activation.
    A torch load raises, so a broken backend switch fails here instead of loading a model."""
    seen = {"config": {"num_labels": 1, "sbert_ce_default_activation_function": IDENTITY},
            "inputs": ["input_ids", "attention_mask", "token_type_ids"],
            "tokenizer": FakeTokenizer()}

    def no_torch(*args, **kwargs):
        raise AssertionError("the torch CrossEncoder was built on the onnx backend")

    fake_sentence_transformers(monkeypatch, no_torch)

    def config(name):
        seen["config_name"] = name
        return types.SimpleNamespace(**seen["config"])

    def download(*, repo_id, filename):
        seen["download"] = (repo_id, filename)
        return f"cache/{filename}"

    def tokenizer(name):
        seen["tokenizer_name"] = name
        return seen["tokenizer"]

    def session(path, *, providers):
        seen["session"] = FakeSession(seen["inputs"])
        seen["session_path"], seen["providers"] = path, providers
        return seen["session"]

    monkeypatch.setattr(onnx_reranker, "AutoConfig", types.SimpleNamespace(from_pretrained=config))
    monkeypatch.setattr(onnx_reranker, "hf_hub_download", download)
    monkeypatch.setattr(onnx_reranker, "AutoTokenizer", types.SimpleNamespace(from_pretrained=tokenizer))
    monkeypatch.setattr(onnx_reranker, "InferenceSession", session)
    return seen


def test_predict_restores_input_order_after_length_sorting(fake_onnx):
    # distinct queries and passages of different lengths; both halves of pair i end in #i
    pairs = [("?" * (i * 13 % 29) + f"#{i}", "w" * (i * 37 % 101) + f"#{i}") for i in range(70)]
    scores = OnnxCrossEncoder("m", "onnx/model.onnx", max_length=512).predict(pairs)
    assert scores.shape == (70,)
    assert scores.tolist() == list(range(70))          # score i is pair i's logit
    calls = fake_onnx["tokenizer"].calls
    assert [len(c["ps"]) for c in calls] == [32, 32, 6]
    sent = [(q, p) for c in calls for q, p in zip(c["qs"], c["ps"])]
    assert all(q.rsplit("#", 1)[1] == p.rsplit("#", 1)[1] for q, p in sent)   # a query stays with its passage
    lengths = [len(q) + len(p) for q, p in sent]
    assert lengths == sorted(lengths, reverse=True)    # longest pair first, as sentence-transformers batches


def test_feeds_only_declared_inputs(fake_onnx):
    fake_onnx["inputs"] = ["input_ids", "attention_mask"]     # an export without token_type_ids
    OnnxCrossEncoder("m", "onnx/model.onnx", max_length=512).predict([("q", "a#0"), ("q", "b#1")])
    assert [sorted(f) for f in fake_onnx["session"].feeds] == [["attention_mask", "input_ids"]]


def test_truncates_at_the_configured_max_length(fake_onnx):
    r = Reranker.from_config(cfg_of({"cross_encoder_backend": "onnx",
                                     "cross_encoder_onnx_file": "onnx/model.onnx",
                                     "cross_encoder_max_length": 256}))
    out = r.rerank("q", docs("alpha#0", "beta#1"), top_k=2)
    assert [d.text for d in out] == ["beta#1", "alpha#0"]      # logits 1.0 > 0.0
    (call,) = fake_onnx["tokenizer"].calls
    assert {k: call[k] for k in ("padding", "truncation", "max_length", "return_tensors")} == {
        "padding": True, "truncation": "longest_first", "max_length": 256, "return_tensors": "np"}
    assert fake_onnx["download"] == ("cross-encoder/ms-marco-MiniLM-L-6-v2", "onnx/model.onnx")
    assert fake_onnx["session_path"] == "cache/onnx/model.onnx"       # the downloaded file
    assert fake_onnx["tokenizer_name"] == fake_onnx["config_name"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert fake_onnx["providers"] == ["CPUExecutionProvider"]


@pytest.mark.parametrize("config", [
    {"num_labels": 1},                       # declares none: sentence-transformers applies Sigmoid
    {"num_labels": 1, "sbert_ce_default_activation_function": IDENTITY,
     "sentence_transformers": {"activation_fn": "torch.nn.modules.activation.Sigmoid"}},  # newer key wins
    {"num_labels": 2, "sbert_ce_default_activation_function": IDENTITY},
])
def test_a_model_without_an_identity_activation_is_refused(fake_onnx, config):
    fake_onnx["config"] = config
    with pytest.raises(ValueError, match=(r"retrieval\.cross_encoder_backend.*raw logits.*"
                                          r"retrieval\.cross_encoder_model 'm'")):
        OnnxCrossEncoder("m", "onnx/model.onnx", max_length=512)
    assert "download" not in fake_onnx                 # refused before the file is fetched


@pytest.mark.parametrize("config", [
    {"num_labels": 1, "sbert_ce_default_activation_function": IDENTITY},     # ms-marco MiniLM
    {"num_labels": 1, "sentence_transformers": {"activation_fn": IDENTITY}},  # saved by sentence-transformers >= 4
])
def test_a_model_declaring_identity_is_accepted(fake_onnx, config):
    fake_onnx["config"] = config
    assert OnnxCrossEncoder("m", "onnx/model.onnx", max_length=512).predict([("q", "a#0")]).tolist() == [0.0]


@pytest.mark.parametrize("shape", [(2, 2), (1, 1), (2,)])
def test_an_output_that_is_not_one_logit_per_pair_is_refused(fake_onnx, shape):
    ce = OnnxCrossEncoder("m", "onnx/model.onnx", max_length=512)
    ce.session.run = lambda names, feed: [np.zeros(shape, dtype=np.float32)]
    with pytest.raises(ValueError, match=r"retrieval\.cross_encoder_onnx_file 'onnx/model\.onnx'.*" + re.escape(str(shape))):
        ce.predict([("q", "a#0"), ("q", "b#1")])


def test_backend_file_and_length_are_read_at_first_load(fake_onnx):
    """A caller may set backend, onnx_file and max_length before the first load; the load reads them then (and re-checks the backend)."""
    r = Reranker.from_config(cfg_of({}))
    assert (r.backend, r.onnx_file) == ("torch", "onnx/model_quint8_avx2.onnx")
    r.backend, r.onnx_file, r.max_length = "onnx", "onnx/model.onnx", 128
    r.rerank("q", docs("alpha#0"))
    assert fake_onnx["download"][1] == "onnx/model.onnx"
    assert fake_onnx["tokenizer"].calls[0]["max_length"] == 128


@pytest.mark.parametrize("typo", ["onxx", "openvino"])
def test_backend_typo_is_a_startup_error(typo):
    with pytest.raises(ValueError, match=r"retrieval\.cross_encoder_backend.*" + typo):
        Reranker.from_config(cfg_of({"cross_encoder_backend": typo}))


def test_onnx_with_a_pinned_device_is_refused():
    for device in ("cuda", "cuda:1"):
        with pytest.raises(ValueError, match="the onnx backend runs on CPU"):
            Reranker.from_config(cfg_of({"cross_encoder_backend": "onnx",
                                         "cross_encoder_device": device}))
    for device in ("auto", "cpu"):
        assert Reranker.from_config(cfg_of({"cross_encoder_backend": "onnx",
                                            "cross_encoder_device": device})).backend == "onnx"


@pytest.mark.parametrize("backend", ["onxx", "ONNX"])
def test_a_backend_set_after_construction_is_checked_again_at_first_use(monkeypatch, backend):
    """from_config lowercases and checks; an attribute set later does neither. The first
    load checks again, so a wrong value is refused instead of being scored by torch."""
    def torch(*args, **kwargs):
        raise AssertionError(f"the torch CrossEncoder was built for backend {backend!r}")

    fake_sentence_transformers(monkeypatch, torch)
    r = Reranker.from_config(cfg_of({}))
    r.backend = backend
    with pytest.raises(RerankerExecutionError, match=r"retrieval\.cross_encoder_backend.*" + backend) as exc:
        r.rerank("q", docs("alpha#0", "beta#1"))          # rerank() types every load failure
    assert isinstance(exc.value.__cause__, ValueError)
    with pytest.raises(ValueError, match=r"retrieval\.cross_encoder_backend"):
        r._get_model()                                     # the load itself raises the ValueError


def test_onnx_with_a_device_pinned_after_construction_is_refused_at_first_use(fake_onnx):
    r = Reranker.from_config(cfg_of({}))
    r.backend, r.device = "onnx", "cuda:1"
    with pytest.raises(RerankerExecutionError, match="the onnx backend runs on CPU") as exc:
        r.rerank("q", docs("alpha#0", "beta#1"))
    assert isinstance(exc.value.__cause__, ValueError) and "download" not in fake_onnx   # before any fetch


def test_importing_the_reranker_never_imports_onnxruntime():
    """A fresh interpreter sees an import hoisted to module level; this process cannot,
    because it imported onnx_reranker itself at collection."""
    subprocess.run([sys.executable, "-c",
                    "import sys; import src.retrieval.reranker as m; "
                    "m.Reranker('cross-encoder/ms-marco-MiniLM-L-6-v2', backend='torch'); "
                    "assert 'onnxruntime' not in sys.modules, 'onnxruntime was imported'"],
                   cwd=ROOT, check=True, timeout=60)


@pytest.mark.parametrize("device,kwargs", [
    ("auto", {"max_length": 256}),                       # nothing pinned: no device kwarg
    ("cuda:1", {"max_length": 256, "device": "cuda:1"}),
])
def test_torch_backend_never_imports_onnxruntime(monkeypatch, device, kwargs):
    # None in sys.modules makes `import onnxruntime` raise; dropping the onnx module
    # forces a fresh import, so a torch load that reached it would fail here.
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.delitem(sys.modules, "src.retrieval.onnx_reranker")
    fake_sentence_transformers(monkeypatch, lambda name, **kw: ("CrossEncoder", name, kw))
    r = Reranker.from_config(cfg_of({"cross_encoder_max_length": 256, "cross_encoder_device": device}))
    assert r._get_model() == ("CrossEncoder", "cross-encoder/ms-marco-MiniLM-L-6-v2", kwargs)
    assert "src.retrieval.onnx_reranker" not in sys.modules


def test_load_failure_is_a_typed_reranker_error(fake_onnx, monkeypatch):
    def offline(**kwargs):
        raise OSError("onnx/model_quint8_avx2.onnx is not in the local cache")

    monkeypatch.setattr(onnx_reranker, "hf_hub_download", offline)
    r = Reranker.from_config(cfg_of({"cross_encoder_backend": "onnx"}))
    with pytest.raises(RerankerExecutionError, match=(
            r"onnx backend.*failed while loading or scoring.*not in the local cache")) as exc:
        r.rerank("q", docs("alpha#0", "beta#1"))
    assert isinstance(exc.value.__cause__, OSError)
