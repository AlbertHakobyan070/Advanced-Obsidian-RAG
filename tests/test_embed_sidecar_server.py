"""The GPU embedding sidecar (embed-sidecar/server.py): an OpenAI-compatible
/v1/embeddings in front of EmbeddingGemma 2.

Run:  python -m pytest tests/ -q

No GPU and no model: the service wraps a fake whose encode() returns known
vectors and records what it was handed. Requests go over a real socket to the
real handler, so the wire format (including the base64 form the OpenAI SDK asks
for by default) is what is tested.
"""
import base64
import http.client
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("embed_sidecar_server", ROOT / "embed-sidecar" / "server.py")
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

NATIVE = 8
MODEL = "google/embeddinggemma-2"


class FakeModel:
    """Unit-length rows whose first value tells which text it was for."""

    def __init__(self):
        self.calls = []

    def get_embedding_dimension(self):
        return NATIVE

    def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
        self.calls.append({"texts": list(texts), "batch_size": batch_size,
                           "normalize": normalize_embeddings})
        rows = []
        for t in texts:
            v = np.arange(1, NATIVE + 1, dtype=np.float32) + len(t)
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows)


@pytest.fixture
def live():
    """(model, call) with a server running on a free port; call(path, body) -> (status, json)."""
    model = FakeModel()
    service = server.EmbedService(model, MODEL, "cuda", max_seq_length=1024, truncate_dim=None,
                                  batch_size=16, versions={"torch": "x"})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(service))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None):
        req = urllib.request.Request(base + path, method="GET" if body is None else "POST",
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    yield model, call
    httpd.shutdown()
    httpd.server_close()


def test_health_reports_the_cap_and_settings_it_embeds_with(live):
    _, call = live
    status, body = call("/health")
    assert status == 200
    assert (body["model"], body["max_seq_length"], body["dimension"], body["dtype"]) == (MODEL, 1024, NATIVE, "float32")
    assert body["batch_size"] == 16 and body["device"] == "cuda"


def test_embeddings_response_has_the_openai_shape_and_reports_the_cap(live):
    model, call = live
    status, body = call("/v1/embeddings", {"model": MODEL, "input": ["alpha", "bb"]})
    assert status == 200
    assert body["object"] == "list" and body["model"] == MODEL
    assert [d["index"] for d in body["data"]] == [0, 1]
    assert len(body["data"][0]["embedding"]) == NATIVE
    assert body["max_seq_length"] == 1024                     # the client checks this against its entry
    assert {"prompt_tokens", "total_tokens"} <= set(body["usage"])
    assert model.calls[0]["normalize"] is True and model.calls[0]["batch_size"] == 16


def test_the_text_reaches_the_model_unchanged_so_the_client_owns_the_prefixes(live):
    model, call = live
    call("/v1/embeddings", {"model": MODEL, "input": "task: search result | query: what is x"})
    assert model.calls[0]["texts"] == ["task: search result | query: what is x"]


def test_base64_encoding_round_trips_to_the_same_float32_values(live):
    _, call = live
    _, as_float = call("/v1/embeddings", {"model": MODEL, "input": ["alpha"]})
    _, as_b64 = call("/v1/embeddings", {"model": MODEL, "input": ["alpha"], "encoding_format": "base64"})
    decoded = np.frombuffer(base64.b64decode(as_b64["data"][0]["embedding"]), dtype="<f4")
    np.testing.assert_allclose(decoded, as_float["data"][0]["embedding"], rtol=1e-6)


def test_dimensions_truncates_and_renormalises(live):
    _, call = live
    _, full = call("/v1/embeddings", {"model": MODEL, "input": ["alpha"]})
    _, cut = call("/v1/embeddings", {"model": MODEL, "input": ["alpha"], "dimensions": 3})
    v = np.array(cut["data"][0]["embedding"])
    assert len(v) == 3 and abs(np.linalg.norm(v) - 1) < 1e-6
    head = np.array(full["data"][0]["embedding"])[:3]
    np.testing.assert_allclose(v, head / np.linalg.norm(head), rtol=1e-5)


def test_the_server_default_truncate_dim_applies_when_the_request_names_none():
    service = server.EmbedService(FakeModel(), MODEL, "cuda", 512, truncate_dim=4, batch_size=2)
    assert service.embed(["x"]).shape == (1, 4)
    assert service.embed(["x"], dimensions=6).shape == (1, 6)        # a request overrides it


@pytest.mark.parametrize("body, fragment", [
    ({"model": "some/other-model", "input": ["a"]}, "serves"),         # never substitute a model
    ({"model": MODEL, "input": []}, "non-empty list of strings"),
    ({"model": MODEL, "input": [[1, 2, 3]]}, "non-empty list of strings"),   # token arrays
    ({"model": MODEL, "input": ["a"], "dimensions": NATIVE + 1}, "between 1 and"),
    ({"model": MODEL, "input": ["a"], "dimensions": "512"}, "must be an integer"),
    ({"model": MODEL, "input": ["a"], "encoding_format": "int8"}, "encoding_format"),
])
def test_a_bad_request_is_a_400_naming_the_problem(live, body, fragment):
    model, call = live
    status, err = call("/v1/embeddings", body)
    assert status == 400 and fragment in err["error"]["message"]
    assert model.calls == []                                          # nothing was embedded


def test_unknown_routes_are_404_and_a_model_fault_is_a_500_not_a_silent_empty_answer(live):
    model, call = live
    assert call("/nope")[0] == 404
    model.encode = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
    status, err = call("/v1/embeddings", {"model": MODEL, "input": ["a"]})
    assert status == 500 and "CUDA out of memory" in err["error"]["message"]


def test_the_cap_must_be_a_positive_integer_never_unbounded():
    with pytest.raises(ValueError, match="max_seq_length"):
        server.EmbedService(FakeModel(), MODEL, "cuda", 0, None, 16)
    with pytest.raises(ValueError, match="truncate_dim"):
        server.EmbedService(FakeModel(), MODEL, "cuda", 512, NATIVE + 1, 16)


def test_a_non_integer_environment_value_is_an_error(monkeypatch):
    monkeypatch.setenv("EMBED_MAX_SEQ_LENGTH", "lots")
    with pytest.raises(SystemExit, match="EMBED_MAX_SEQ_LENGTH"):
        server._env_int("EMBED_MAX_SEQ_LENGTH", 512)
    monkeypatch.delenv("EMBED_MAX_SEQ_LENGTH")
    assert server._env_int("EMBED_MAX_SEQ_LENGTH", 512) == 512         # the bounded default


# --- request limits (EMBED_MAX_BODY_BYTES, EMBED_MAX_INPUTS) ------------------------------

def _serve(service, **handler_kwargs):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(service, **handler_kwargs))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _post(httpd, headers, body=b"", path="/v1/embeddings"):
    """POST with exactly `headers` (http.client adds no Content-Length of its own on this
    path) and a 5 s timeout, so a server that blocks on a bad length fails the test instead
    of hanging it. Refused requests carry no body: unread bytes make Windows reset the socket."""
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
    try:
        conn.putrequest("POST", path, skip_accept_encoding=True)
        for name, value in headers.items():
            conn.putheader(name, value)
        conn.endheaders()
        if body:
            conn.send(body)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


@pytest.fixture
def plain_server():
    """(model, httpd) built as before the limits existed: make_handler(service) alone."""
    model = FakeModel()
    httpd = _serve(server.EmbedService(model, MODEL, "cuda", 1024, None, 16))
    yield model, httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def capped_server():
    """(model, httpd) with small limits: 3 inputs, 300-byte bodies."""
    model = FakeModel()
    httpd = _serve(server.EmbedService(model, MODEL, "cuda", 1024, None, 16, max_inputs=3),
                   max_body_bytes=300)
    yield model, httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("length, status, fragment", [
    (None, 411, "Content-Length"),                 # chunked, or a bare POST: nothing to bound
    ("lots", 400, "Content-Length"),
    ("0", 400, "Content-Length"),
    ("-1", 400, "Content-Length"),                 # rfile.read(-1) blocked until the peer hung up
    (str(10 ** 12), 413, "EMBED_MAX_BODY_BYTES"),  # read whole, it was unbounded memory
])
def test_a_body_length_the_server_cannot_bound_is_refused_before_a_byte_is_read(
        plain_server, length, status, fragment):
    model, httpd = plain_server
    got, err = _post(httpd, {} if length is None else {"Content-Length": length})
    assert got == status and fragment in err["error"]["message"]
    assert model.calls == []


def test_the_body_cap_is_exact(capped_server):
    model, httpd = capped_server
    body = json.dumps({"model": MODEL, "input": ["a"]}).encode()
    padded = body + b" " * (300 - len(body))                  # JSON ignores trailing whitespace
    assert _post(httpd, {"Content-Length": "300"}, padded)[0] == 200
    status, err = _post(httpd, {"Content-Length": "301"})
    assert status == 413 and "at most 300" in err["error"]["message"]


def test_more_inputs_than_the_cap_is_a_400_naming_the_setting(capped_server):
    model, httpd = capped_server

    def embed(n):
        body = json.dumps({"model": MODEL, "input": ["x"] * n}).encode()
        return _post(httpd, {"Content-Length": str(len(body))}, body)

    assert embed(3)[0] == 200
    status, err = embed(4)
    assert status == 400 and "EMBED_MAX_INPUTS" in err["error"]["message"]
    assert [len(c["texts"]) for c in model.calls] == [3]          # the refused one embedded nothing


def test_the_limits_must_be_positive_integers():
    with pytest.raises(ValueError, match="max_inputs"):
        server.EmbedService(FakeModel(), MODEL, "cuda", 512, None, 16, max_inputs=0)
    with pytest.raises(ValueError, match="max_body_bytes"):
        server.make_handler(server.EmbedService(FakeModel(), MODEL, "cuda", 512, None, 16),
                            max_body_bytes=0)


def test_the_default_limits_clear_what_the_project_sends():
    """The client's largest batch is embedding.batch_size texts (the knowledge-map walk's one
    call per chapter map is smaller); the body cap holds the input cap's worth of the longest
    chunks (~10k characters) at 6 bytes a character, a \\uXXXX escape apiece."""
    shipped = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))
    assert server.DEFAULT_MAX_INPUTS >= 10 * shipped["embedding"]["batch_size"]
    assert server.DEFAULT_MAX_BODY_BYTES >= server.DEFAULT_MAX_INPUTS * 10_000 * 6


def test_the_projects_embedding_client_passes_the_default_limits():
    """The contract end to end: the OpenAI SDK behind the project's `kind: openai` entries
    sends a Content-Length (no 411), and a batch of the shipped size clears both caps."""
    from src.embeddings.embedder import _OpenAIEmbedding

    model = FakeModel()
    httpd = _serve(server.EmbedService(model, MODEL, "cuda", 1024, None, 16))
    try:
        client = _OpenAIEmbedding(MODEL, "unused", None, max_seq_length=1024,
                                  base_url=f"http://127.0.0.1:{httpd.server_address[1]}/v1")
        vectors = client.embed([f"chunk {i}" for i in range(100)])
        assert len(vectors) == 100 and len(vectors[0]) == NATIVE
        assert len(model.calls) == 1
    finally:
        httpd.shutdown()
        httpd.server_close()


# --- rerank mode (SIDECAR_TASK=rerank) ------------------------------------------------

RERANKER = "BAAI/bge-reranker-v2-m3"


class FakeCrossEncoder:
    """Scores each (query, document) pair by the document's length, and records the pairs."""

    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size, show_progress_bar):
        self.calls.append({"pairs": list(pairs), "batch_size": batch_size})
        return np.array([float(len(d)) for _, d in pairs], dtype=np.float32)


@pytest.fixture
def live_rerank():
    """(model, base_url, call) with a rerank server on a free port."""
    model = FakeCrossEncoder()
    service = server.RerankService(model, RERANKER, "cuda", max_seq_length=512, batch_size=16)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(service))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None):
        req = urllib.request.Request(base + path, method="GET" if body is None else "POST",
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    yield model, base, call
    httpd.shutdown()
    httpd.server_close()


def test_rerank_returns_every_document_best_first_with_its_index(live_rerank):
    model, _, call = live_rerank
    status, body = call("/v1/rerank", {"model": RERANKER, "query": "q", "documents": ["bb", "a", "cccc"]})
    assert status == 200 and body["model"] == RERANKER
    assert body["results"] == [{"index": 2, "relevance_score": 4.0}, {"index": 0, "relevance_score": 2.0},
                               {"index": 1, "relevance_score": 1.0}]
    assert model.calls[0] == {"pairs": [("q", "bb"), ("q", "a"), ("q", "cccc")], "batch_size": 16}
    assert call("/health")[1]["task"] == "rerank"


def test_rerank_top_n_keeps_the_best_n_and_the_bare_model_name_is_accepted(live_rerank):
    _, _, call = live_rerank
    status, body = call("/v1/rerank", {"model": "bge-reranker-v2-m3", "query": "q",
                                       "documents": ["bb", "a", "cccc"], "top_n": 1})
    assert status == 200 and [r["index"] for r in body["results"]] == [2]


@pytest.mark.parametrize("body, fragment", [
    ({"model": "cross-encoder/ms-marco-MiniLM-L-6-v2", "query": "q", "documents": ["a"]}, "serves"),
    ({"model": RERANKER, "query": " ", "documents": ["a"]}, "query"),
    ({"model": RERANKER, "query": "q", "documents": []}, "non-empty list of strings"),
    ({"model": RERANKER, "query": "q", "documents": [3]}, "non-empty list of strings"),
    ({"model": RERANKER, "query": "q", "documents": ["a"], "top_n": 0}, "top_n"),
    ({"model": RERANKER, "query": "q", "documents": ["a"], "top_n": True}, "top_n"),
])
def test_a_bad_rerank_request_is_a_400_and_scores_nothing(live_rerank, body, fragment):
    model, _, call = live_rerank
    status, err = call("/v1/rerank", body)
    assert status == 400 and fragment in err["error"]["message"]
    assert model.calls == []


def test_a_rerank_server_has_no_embeddings_route_and_a_short_score_list_is_a_500(live_rerank):
    model, _, call = live_rerank
    assert call("/v1/embeddings", {"model": RERANKER, "input": ["a"]})[0] == 404
    model.predict = lambda pairs, **k: np.array([1.0])          # one score for two documents
    status, err = call("/v1/rerank", {"model": RERANKER, "query": "q", "documents": ["a", "b"]})
    assert status == 500 and "refusing to rank" in err["error"]["message"]


def test_the_body_limits_cover_the_rerank_route_too():
    model = FakeCrossEncoder()
    httpd = _serve(server.RerankService(model, RERANKER, "cuda", 512, 16), max_body_bytes=100)
    try:
        assert _post(httpd, {}, path="/v1/rerank")[0] == 411
        assert _post(httpd, {"Content-Length": "101"}, path="/v1/rerank")[0] == 413
        assert model.calls == []
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_the_projects_http_reranker_reads_this_server(live_rerank):
    """The contract end to end: rerank_mode http, configured as config.yaml names the model."""
    from src.retrieval.reranker import Reranker
    from src.retrieval.retriever import RetrievedDoc

    _, base, _ = live_rerank
    rr = Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", mode="http",
                  http_url=base + "/v1", http_model="bge-reranker-v2-m3")
    docs = [RetrievedDoc(id=i, text=t, metadata={}) for i, t in (("a", "xx"), ("b", "x"), ("c", "xxx"))]
    top = rr.rerank("q", docs, top_k=2)
    assert [d.id for d in top] == ["c", "a"] and top[0].rerank_score == 3.0
