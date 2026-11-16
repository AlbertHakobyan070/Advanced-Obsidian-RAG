"""
Decision-model reranker for the spike in docs/decision-rerank-spike.md.

Serves /v1/rerank (the shape `rerank_mode: http` reads) with a Jev-style
decision model behind it, reusing embed-sidecar/server.py's HTTP layer and
request checks unchanged; only the model wrapper is new. Point the bench at it
through retrieval.rerank_http in a local config.yaml, uncommitted: the spike's
runs set base_url, model and a longer timeout (a whole pool takes minutes on Kev).

    DECISION_MODEL=nanojev   nano-jev v1.0 in process (CPU): score =
                             P("directly answers") of its `relevance` decision,
                             with the model card's template, options and
                             calibration temperature
    DECISION_MODEL=kev4b     Kev-4B behind llama.cpp's /v1/systemone (LLAMA_URL):
                             score = P(true) of one `noul` question about
                             state {"query", "passage"}

    DECISION_HOST / DECISION_PORT   127.0.0.1 / 8105
    LLAMA_URL                       http://127.0.0.1:8106   (kev4b only)
    KEV_PARALLEL                    4   requests in flight (llama-server's slots)

Pointwise on purpose: each (query, passage) pair is scored on its own, so the
order of the candidates in a request cannot change any score. Fails loudly: a
bad or missing probability is an exception (HTTP 500), never a default score.
"""
from __future__ import annotations

import json
import os
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "embed-sidecar"))
import server as sidecar  # noqa: E402  (embed-sidecar/server.py)

NANOJEV_REPO, NANOJEV_REV = "sdmlai/nano-jev", "ffee345e97797bef0948561461ea54fe558588a0"
NANOJEV_OPTIONS = ["irrelevant", "partially relevant", "directly answers"]
KEV_INSTRUCTIONS = "Does the passage directly answer the query?"


class NanoJev:
    """The model card's plain-transformers recipe, batched over pairs."""

    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(NANOJEV_REPO, revision=NANOJEV_REV)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            NANOJEV_REPO, revision=NANOJEV_REV).eval()
        with open(hf_hub_download(NANOJEV_REPO, "calibration.json", revision=NANOJEV_REV)) as f:
            self.temp = float(json.load(f)["relevance"])

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        n = len(NANOJEV_OPTIONS)
        out = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            firsts = [f"question: How relevant is this passage to the query: {q} option: {o}"
                      for q, _ in chunk for o in NANOJEV_OPTIONS]
            seconds = [p for _, p in chunk for _ in NANOJEV_OPTIONS]
            enc = self.tok(firsts, seconds, truncation="only_second", max_length=512,
                           padding=True, return_tensors="pt")
            with self.torch.no_grad():
                logits = self.model(**enc).logits.squeeze(-1).view(len(chunk), n)
            probs = self.torch.softmax(logits / self.temp, dim=1)
            out.extend(probs[:, NANOJEV_OPTIONS.index("directly answers")].tolist())
        return out


def kev_probability(response: dict) -> float:
    """P(true) of the `answer` question in a /v1/systemone response, as llama.cpp
    b11429 returns it: {"answers": {"answer": {"type": "noul", "noul": p}}, ...}."""
    try:
        p = response["answers"]["answer"]["noul"]
    except (KeyError, TypeError):
        raise ValueError(f"no answers.answer.noul in /v1/systemone response: {response!r}") from None
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
        raise ValueError(f"answers.answer.noul is not a probability: {p!r}")
    return float(p)


class Kev:
    """One /v1/systemone request per pair, `parallel` in flight at once (match
    llama-server's slot count: it batches concurrent prompts on the GPU)."""

    def __init__(self, url: str, parallel: int = 4):
        import httpx
        self.client = httpx.Client(base_url=url.rstrip("/"), timeout=300)
        self.parallel = parallel

    def _one(self, pair):
        q, p = pair
        body = {"state": {"query": q, "passage": p},
                "questions": {"answer": {"type": "noul", "instructions": KEV_INSTRUCTIONS}}}
        r = self.client.post("/v1/systemone", json=body)
        r.raise_for_status()
        return kev_probability(r.json())

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.parallel) as pool:
            return list(pool.map(self._one, pairs))          # map keeps the input order


def main() -> None:
    which = os.environ.get("DECISION_MODEL", "")
    if which == "nanojev":
        model, model_id = NanoJev(), "nano-jev"
    elif which == "kev4b":
        model, model_id = Kev(os.environ.get("LLAMA_URL", "http://127.0.0.1:8106"),
                              int(os.environ.get("KEV_PARALLEL", "4"))), "kev-4b"
    else:
        raise SystemExit(f"DECISION_MODEL={which!r}: must be 'nanojev' or 'kev4b'")
    service = sidecar.RerankService(model, model_id, device="cpu" if which == "nanojev" else "llama.cpp",
                                    max_seq_length=512, batch_size=16, dtype="float32",
                                    versions={"decision_model": which})
    host = os.environ.get("DECISION_HOST", "127.0.0.1")
    port = int(os.environ.get("DECISION_PORT", "8105"))
    sidecar.log.info("ready: %s", json.dumps(service.health()))
    ThreadingHTTPServer((host, port), sidecar.make_handler(service)).serve_forever()


if __name__ == "__main__":
    main()
