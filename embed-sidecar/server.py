"""
Embedding sidecar -- EmbeddingGemma 2 on a GPU behind an OpenAI-compatible
/v1/embeddings, in its own venv.

Why a sidecar and not a model inside the project venv: EmbeddingGemma 2 needs
sentence-transformers >= 6.1.0, transformers >= 5.19 and torchvision, and the
project venv pins an older stack (and a CPU-only torch). Serving it from here
lets the rest of the project reach it through the existing `embedding.providers`
registry (kind: openai) with nothing upgraded.

Contract:

    GET  /health          -> {"ok": true, "model", "device", "dtype",
                              "max_seq_length", "dimension", "truncate_dim",
                              "batch_size", "versions": {...}}
    POST /v1/embeddings   {"model": "<the served model id>",
                           "input": "text" | ["text", ...],
                           "dimensions": 512,                # optional, Matryoshka
                           "encoding_format": "float"|"base64"}
                          -> the OpenAI embeddings response, plus one extra
                             top-level field, "max_seq_length", which the
                             client checks against the length its fingerprint
                             declares.

Deliberate choices:

  * NO PREFIXES. The client sends already-prefixed text (the registry entry's
    query_prefix / doc_prefix). A prefix applied here too would be applied
    twice, and the fingerprint could not see it.
  * max_seq_length is ALWAYS bounded. sentence-transformers' own default for
    this model is ~1e30, i.e. unbounded: 500 real chunks reached 7.6 GB RSS.
    EMBED_MAX_SEQ_LENGTH defaults to 512 (like-for-like with the bge-small
    index) and must be a positive integer.
  * fp32 only. Pascal has no native bf16 and fp16 is NaN or silently degraded
    on this model.
  * Text-only load (vision and audio towers dropped): 271M params, ~1.7 GB.
  * A request for another model id, a bad `dimensions`, or non-string input is
    an HTTP 400. Nothing is substituted and nothing falls back to the CPU: if
    EMBED_DEVICE asks for CUDA and torch cannot see it, startup fails.
  * `dimensions` (or EMBED_TRUNCATE_DIM as the server default) truncates the
    768-d vector to its first N values and RE-NORMALISES it, as the model card
    says Matryoshka truncation requires.

Configuration, all environment variables:

    SIDECAR_TASK           embed   embed | rerank (rerank: see RERANK MODE below)
    EMBED_MODEL            google/embeddinggemma-2
    EMBED_MAX_SEQ_LENGTH   512
    EMBED_TRUNCATE_DIM     (unset = keep all 768)
    EMBED_BATCH_SIZE       16      sentence-transformers' internal GPU batch
    EMBED_DEVICE           cuda    cuda | cuda:N | cpu. Pick the physical card
                                   with CUDA_VISIBLE_DEVICES (index 0 inside).
    EMBED_HOST / EMBED_PORT  127.0.0.1 / 8104
    EMBED_MAX_INPUTS       1024    texts in one /v1/embeddings request; more is a 400
    EMBED_MAX_BODY_BYTES   67108864 (64 MiB) request body cap, both routes: a larger
                                   Content-Length is a 413, a missing one a 411, one
                                   that is not a positive integer a 400

Standard library HTTP server on purpose: the verified venv already holds the
whole dependency set, and one GPU serialises requests anyway.

RERANK MODE (SIDECAR_TASK=rerank). The same server serves a cross-encoder
instead, behind the /v1/rerank shape the project's `rerank_mode: http` client
(src/retrieval/reranker.py) reads, so a big reranker runs on a GPU outside the
CPU-only project venv:

    GET  /health      -> {"ok": true, "task": "rerank", "model", "device", "dtype",
                          "max_seq_length", "batch_size", "versions"}
    POST /v1/rerank   {"model": "<served id, or its name after the last '/'>",
                       "query": "text", "documents": ["text", ...], "top_n": N}
                      -> {"model", "results": [{"index": i, "relevance_score": x}, ...]}
                         best first, top_n long (default: every document)

    RERANK_MODEL     BAAI/bge-reranker-v2-m3
    EMBED_MAX_SEQ_LENGTH, EMBED_BATCH_SIZE, EMBED_DEVICE, EMBED_HOST / EMBED_PORT,
    EMBED_MAX_BODY_BYTES
                     as above (the config's rerank_http.base_url says :8101); `documents`
                     has no count cap of its own, only the body cap

  * The bare name is accepted because retrieval.rerank_http.model names the model
    that way (`bge-reranker-v2-m3`); any other id is a 400.
  * relevance_score is the raw logit (no sigmoid): the client only sorts on it.
  * fp32, checked after the load: a model that loaded in another dtype stops startup.
  * (query, document) pairs go to the model unchanged and are truncated to
    EMBED_MAX_SEQ_LENGTH tokens, as the in-process cross_encoder mode does.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("embed-sidecar")

DEFAULT_MODEL = "google/embeddinggemma-2"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
# Request limits (EMBED_MAX_INPUTS, EMBED_MAX_BODY_BYTES). Every request waits on the one
# model lock, and its body is read whole before that, so both are bounded. The project's
# largest requests: an index batch is embedding.batch_size texts (100 shipped, editable in
# the console), and the knowledge-map graph walk embeds every node of one chapter map in a
# single call (node_cap 40, raised by gap-fill: low hundreds). 1024 clears both with room
# to spare. The body cap is 1024 of the longest chunks any lane writes (canvas nodes run to
# ~9.4k characters, ~10k with their Connections footer) at 6 bytes a character, a \uXXXX
# escape apiece (the worst case, non-Latin text such as the Armenian vault): ~61 MB.
# ponytail: the cap is per request; N requests at once can hold N bodies before the lock.
DEFAULT_MAX_INPUTS = 1024
DEFAULT_MAX_BODY_BYTES = 64 * 1024 * 1024


class RequestError(Exception):
    """A bad request: becomes an HTTP 400 with the message in the body."""


class EmbedService:
    """The loaded model plus the settings that decide what its vectors are.
    `model` needs `.encode(texts, batch_size=, normalize_embeddings=,
    show_progress_bar=)` and `.get_embedding_dimension()` (a SentenceTransformer,
    or a fake in tests)."""

    def __init__(self, model, model_id: str, device: str, max_seq_length: int,
                 truncate_dim: int | None, batch_size: int, versions: dict | None = None,
                 max_inputs: int = DEFAULT_MAX_INPUTS):
        if max_seq_length < 1:
            raise ValueError(f"max_seq_length must be a positive integer, got {max_seq_length}")
        if max_inputs < 1:
            raise ValueError(f"max_inputs must be a positive integer, got {max_inputs}")
        self.model = model
        self.model_id = model_id
        self.device = device
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.max_inputs = max_inputs
        self.native_dim = int(model.get_embedding_dimension())
        if truncate_dim is not None and not 1 <= truncate_dim <= self.native_dim:
            raise ValueError(f"truncate_dim {truncate_dim} is outside 1..{self.native_dim}")
        self.truncate_dim = truncate_dim
        self.versions = versions or {}
        self._lock = threading.Lock()

    def embed(self, texts: list[str], dimensions: int | None = None) -> np.ndarray:
        dim = dimensions if dimensions is not None else self.truncate_dim
        if dim is not None and not 1 <= dim <= self.native_dim:
            raise RequestError(f"dimensions must be between 1 and {self.native_dim}, got {dim}")
        with self._lock:                                  # one GPU: one encode at a time
            vecs = np.asarray(self.model.encode(
                texts, batch_size=self.batch_size, normalize_embeddings=True,
                show_progress_bar=False), dtype=np.float32)
        if dim is not None and dim < self.native_dim:
            vecs = vecs[:, :dim]
            vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs

    def health(self) -> dict:
        return {
            "ok": True, "model": self.model_id, "device": self.device, "dtype": "float32",
            "max_seq_length": self.max_seq_length, "dimension": self.truncate_dim or self.native_dim,
            "truncate_dim": self.truncate_dim, "batch_size": self.batch_size,
            "versions": self.versions,
        }


def embeddings_response(service: EmbedService, body: dict) -> dict:
    """The OpenAI embeddings response for one request body; RequestError on a
    request this server will not answer."""
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    if body.get("model") != service.model_id:
        raise RequestError(f"this server serves {service.model_id!r}, not {body.get('model')!r}")
    texts = body.get("input")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise RequestError("input must be a string or a non-empty list of strings")
    if len(texts) > service.max_inputs:                  # one request would hold the lock that long
        raise RequestError(f"input holds {len(texts)} texts; this server embeds at most "
                           f"{service.max_inputs} per request (EMBED_MAX_INPUTS)")
    fmt = body.get("encoding_format", "float")
    if fmt not in ("float", "base64"):
        raise RequestError(f"encoding_format must be 'float' or 'base64', got {fmt!r}")
    dimensions = body.get("dimensions")
    if dimensions is not None and (isinstance(dimensions, bool) or not isinstance(dimensions, int)):
        raise RequestError(f"dimensions must be an integer, got {dimensions!r}")

    vecs = service.embed(texts, dimensions)
    data = [{"object": "embedding", "index": i,
             "embedding": (base64.b64encode(v.astype("<f4").tobytes()).decode("ascii")
                           if fmt == "base64" else v.tolist())}
            for i, v in enumerate(vecs)]
    return {"object": "list", "data": data, "model": service.model_id,
            # ponytail: tokens are not counted (the SDK only needs the fields to exist)
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
            "max_seq_length": service.max_seq_length}


class RerankService:
    """A loaded cross-encoder. `model` needs `.predict(pairs, batch_size=,
    show_progress_bar=)` returning one score per (query, document) pair (a
    CrossEncoder, or a fake in tests)."""

    def __init__(self, model, model_id: str, device: str, max_seq_length: int,
                 batch_size: int, dtype: str = "float32", versions: dict | None = None):
        if max_seq_length < 1:
            raise ValueError(f"max_seq_length must be a positive integer, got {max_seq_length}")
        self.model = model
        self.model_id = model_id
        self.served_names = {model_id, model_id.rsplit("/", 1)[-1]}
        self.device = device
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.dtype = dtype
        self.versions = versions or {}
        self._lock = threading.Lock()

    def score(self, query: str, documents: list[str]) -> list[float]:
        with self._lock:                                  # one GPU: one predict at a time
            raw = self.model.predict([(query, d) for d in documents],
                                     batch_size=self.batch_size, show_progress_bar=False)
        scores = np.asarray(raw, dtype=np.float64).reshape(-1)
        if scores.size != len(documents) or not np.isfinite(scores).all():
            raise RuntimeError(f"the model returned {scores.size} score(s) for {len(documents)} "
                               f"document(s), or a non-finite one: refusing to rank on that")
        return scores.tolist()

    def health(self) -> dict:
        return {"ok": True, "task": "rerank", "model": self.model_id, "device": self.device,
                "dtype": self.dtype, "max_seq_length": self.max_seq_length,
                "batch_size": self.batch_size, "versions": self.versions}


def rerank_response(service: RerankService, body: dict) -> dict:
    """The /v1/rerank response for one request body; RequestError on a request
    this server will not answer."""
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    if body.get("model") not in service.served_names:
        raise RequestError(f"this server serves {service.model_id!r}, not {body.get('model')!r}")
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        raise RequestError("query must be a non-empty string")
    docs = body.get("documents")
    if not isinstance(docs, list) or not docs or not all(isinstance(d, str) for d in docs):
        raise RequestError("documents must be a non-empty list of strings")
    top_n = body.get("top_n", len(docs))
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise RequestError(f"top_n must be a positive integer, got {top_n!r}")

    scores = service.score(query, docs)
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:top_n]
    return {"model": service.model_id,
            "results": [{"index": i, "relevance_score": scores[i]} for i in order]}


def make_handler(service: EmbedService | RerankService,
                 max_body_bytes: int = DEFAULT_MAX_BODY_BYTES):
    if max_body_bytes < 1:
        raise ValueError(f"max_body_bytes must be a positive integer, got {max_body_bytes}")
    route, respond = (("/v1/rerank", rerank_response) if isinstance(service, RerankService)
                      else ("/v1/embeddings", embeddings_response))

    class Handler(BaseHTTPRequestHandler):
        def _refuse(self, status: int, message: str) -> None:
            self._send(status, {"error": {"message": message, "type": "invalid_request_error"}})

        def _send(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, service.health())
            else:
                self._send(404, {"error": {"message": f"no route GET {self.path}"}})

        def do_POST(self):
            if self.path != route:
                self._send(404, {"error": {"message": f"no route POST {self.path}"}})
                return
            # The body is read whole, so its length is checked before a byte is: a length
            # nobody bounds is unbounded memory, and rfile.read(-1) on a negative one blocks
            # until the peer hangs up. A refused body is never read; the connection closes.
            length = self.headers.get("Content-Length")
            if length is None:
                self._refuse(411, "Content-Length is required")
                return
            try:
                size = int(length)
            except ValueError:
                size = 0
            if size < 1:
                self._refuse(400, f"Content-Length must be a positive integer, got {length!r}")
                return
            if size > max_body_bytes:
                self._refuse(413, f"the body is {size} bytes; this server takes at most "
                                  f"{max_body_bytes} (EMBED_MAX_BODY_BYTES)")
                return
            try:
                body = json.loads(self.rfile.read(size))
                self._send(200, respond(service, body))
            except (RequestError, ValueError) as e:        # ValueError covers bad JSON
                self._send(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            except Exception as e:                         # a real fault: say so, and log it
                log.error("%s failed:\n%s", route, traceback.format_exc())
                self._send(500, {"error": {"message": f"{type(e).__name__}: {e}", "type": "server_error"}})

        def log_message(self, fmt, *args):
            log.info("%s %s", self.address_string(), fmt % args)

    return Handler


def _env_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{name}={raw!r} is not an integer")


def _device(torch) -> str:
    device = os.environ.get("EMBED_DEVICE", "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"EMBED_DEVICE={device} but torch cannot see a CUDA device "
                         f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}); "
                         f"set EMBED_DEVICE=cpu to run on the CPU on purpose")
    return device


def load_service() -> EmbedService:
    # sentence-transformers honours SENTENCE_TRANSFORMERS_HOME over HF_HOME, and
    # this machine sets it user-wide to a folder that does not hold the weights:
    # left alone it starts a second 1.5 GB download. Drop it so HF_HUB_CACHE rules.
    os.environ.pop("SENTENCE_TRANSFORMERS_HOME", None)

    import sentence_transformers
    import torch
    import transformers
    from sentence_transformers import SentenceTransformer

    model_id = os.environ.get("EMBED_MODEL", DEFAULT_MODEL)
    device = _device(torch)
    max_seq_length = _env_int("EMBED_MAX_SEQ_LENGTH", 512)
    log.info("loading %s on %s, fp32, text-only", model_id, device)
    model = SentenceTransformer(
        model_id, device=device, model_kwargs={"torch_dtype": torch.float32},
        config_kwargs={"vision_config": None, "audio_config": None})
    model.max_seq_length = max_seq_length
    return EmbedService(model, model_id, device, max_seq_length,
                        _env_int("EMBED_TRUNCATE_DIM", None), _env_int("EMBED_BATCH_SIZE", 16),
                        versions={"torch": torch.__version__,
                                  "sentence_transformers": sentence_transformers.__version__,
                                  "transformers": transformers.__version__},
                        max_inputs=_env_int("EMBED_MAX_INPUTS", DEFAULT_MAX_INPUTS))


def load_rerank_service() -> RerankService:
    os.environ.pop("SENTENCE_TRANSFORMERS_HOME", None)       # see load_service

    import sentence_transformers
    import torch
    import transformers
    from sentence_transformers import CrossEncoder

    model_id = os.environ.get("RERANK_MODEL", DEFAULT_RERANK_MODEL)
    device = _device(torch)
    max_seq_length = _env_int("EMBED_MAX_SEQ_LENGTH", 512)
    log.info("loading cross-encoder %s on %s, fp32, max_length %d", model_id, device, max_seq_length)
    model = CrossEncoder(model_id, device=device, max_length=max_seq_length,
                         model_kwargs={"torch_dtype": torch.float32},
                         activation_fn=torch.nn.Identity())
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    if dtypes != ["torch.float32"]:
        raise SystemExit(f"{model_id} loaded with parameter dtype(s) {dtypes}, not float32")
    return RerankService(model, model_id, device, max_seq_length, _env_int("EMBED_BATCH_SIZE", 16),
                         versions={"torch": torch.__version__,
                                   "sentence_transformers": sentence_transformers.__version__,
                                   "transformers": transformers.__version__})


def main() -> None:
    task = os.environ.get("SIDECAR_TASK", "embed")
    if task not in ("embed", "rerank"):
        raise SystemExit(f"SIDECAR_TASK={task!r}: must be 'embed' or 'rerank'")
    service = load_rerank_service() if task == "rerank" else load_service()
    host, port = os.environ.get("EMBED_HOST", "127.0.0.1"), _env_int("EMBED_PORT", 8104)
    handler = make_handler(service, _env_int("EMBED_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES))
    log.info("ready: %s", json.dumps(service.health()))
    ThreadingHTTPServer((host, port), handler).serve_forever()


if __name__ == "__main__":
    main()
