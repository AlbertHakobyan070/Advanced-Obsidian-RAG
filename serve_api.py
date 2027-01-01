"""
serve_api.py — Warm HTTP endpoint for the RAG, for agents and bots.

Loads the pipeline ONCE at startup and keeps it warm, so every request is a
sub-second-to-proxy-latency HTTP call instead of a 350MB cold reload. Returns
compact JSON (not HTML) so an agent can read the answer directly with one curl,
without browser automation / page snapshots / vision tokens.

Run (inside your venv, from project root):
    python -m uvicorn serve_api:app --host 127.0.0.1 --port 8051

Endpoints (agent-facing; GET /schema returns this list machine-readably):
    GET  /health       -> {"ready": true}
    GET  /schema       -> endpoint + knob discovery for agents
    GET  /config       -> live retrieval/generation defaults and provenance
    GET  /providers    -> configured generation backends and key readiness
    GET  /stats        -> corpus size, per-domain / per-file-type breakdown
    GET  /outline      -> what the vault holds: sources by domain/course, maps apart
    GET  /outline/{source} -> one file's chapters, or a map's concepts and their pages
    GET  /history      -> recent calls and effective retrieval settings
    GET  /chunks/{id}  -> fetch one stable evidence id when lookup is available
    GET  /omnisearch   -> raw LIVE-vault results (Obsidian passthrough)
    POST /search       -> retrieval ONLY (chunks + labels + text; no LLM needed)
    POST /query        -> full RAG (retrieve + grounded, cited generation)
    POST /query/stream -> /query as Server-Sent Events: retrieval, answer deltas, done
    POST /graph/expand -> Graph RAG: walk canvas edges, no LLM (mode c)
    POST /answer       -> generate over a CALLER-SUPPLIED doc set (modes a + b)
    POST /evidence_pack -> search (+ optional walk) per sub-question, no LLM
    POST /compare      -> bounded query tree across retrieval/provider branches
    GET  /compare/options -> ready-to-post branch sets for /compare
    POST /compare/stream -> /compare as Server-Sent Events: branches stream side by side
    POST /config       -> live-update retrieval defaults

Query (cmd.exe — escaped quotes; PowerShell needs Invoke-RestMethod instead):
    curl.exe -s -X POST http://127.0.0.1:8051/query ^
         -H "Content-Type: application/json" ^
         -d "{\"q\": \"What does the retention policy say about backups?\"}"

Per-query knobs (all optional, never restart anything):
    {"q": "...", "top_k": 10}            # override rerank_top_k for this call
    {"q": "...", "preset": "code"}       # named bundle from retrieval.presets
    {"q": "...", "auto_preset": false}   # config-only comparison baseline
    {"q": "...", "hyde": false}          # force HyDE off (or on) for this call
    {"q": "...", "hype": true}           # HyPE question-matching lane on/off
    {"q": "...", "omnisearch": true}     # add the live-vault lane (Obsidian open)
    {"q": "...", "rerank": "lexical"}    # per-call reranking method
    {"q": "...", "rerank_instruction": "prefer worked procedures"}
                                         # ranking CRITERION for this call
    {"q": "...", "provider": "name"}      # configured generation backend
    {"q": "...", "model": "model-id"}     # optional model on that backend
    {"q": "...", "retrieve_only": true}  # skip generation, return the chunks
    {"q": "...", "include_text": 800}    # attach up to N chars of each source
    {"q": "...", "max_tokens": 800}      # the ANSWER's token budget (+ thinking_headroom)

Sources carry stable evidence ids plus their indexed origin ids and lookup
availability. Successful /query and generated /compare
branches also report generation backend/protocol/model/usage provenance; the
retrieval echo reports the effective preset, reranker model and max length.

Defaults (live-update the warm pipeline; persist=true also writes config.yaml):
    curl.exe -s -X POST http://127.0.0.1:8051/config ^
         -H "Content-Type: application/json" ^
         -d "{\"rerank_top_k\": 10, \"persist\": true}"

Port 8051 by default — pick any free port (8000 often collides with Jupyter)."""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import queue
import re
import threading
import time
import traceback
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, ClassVar, Iterator, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, PrivateAttr, ValidationError, model_validator
from sse_starlette import EventSourceResponse, JSONServerSentEvent
from starlette.concurrency import run_in_threadpool

from src.generation.citation_audit import AUDIT_MODES
from src.generation.generator import Generator, StageMark
from src.generation.stream_display import DisplayText
from src.llm.llm_client import REASONING_EFFORTS, LLMClient, efforts_for
from src.knowledge_map.walk import KM_PREFIX, UnknownMapNodeError
from src.pipeline import RAGPipeline
from src.profiles import fill, load_profiles
from src.retrieval.evidence_pack import build_evidence_pack
from src.retrieval.outline import source_outline
from src.retrieval.relevance_gate import GATE_SCORERS
from src.retrieval.retriever import LANES, RetrievedDoc, _clean_lane_set, _clean_lane_weights
from src.retrieval.reranker import RERANK_MODES, RerankerExecutionError
from src.utils.config_loader import Config, load_config, persist_config_values
from src.utils.http_guard import (GuardSettings, check_serve_only_routes, guard_settings, install_cors,
                                  install_guard)
from src.utils.provenance import (PROVENANCE, RouteUnavailableError, UnstampedProvenanceError,
                                   provenance_of)
from src.utils.branding import QUERY_API_TITLE, QUERY_SERVICE
from src.utils.release import PRODUCT_VERSION, git_head
from src.utils.logger import get_logger

log = get_logger(__name__)

# Holds the warm pipeline; built once in the lifespan handler below.
_STATE: dict = {}

# Rolling call history (in-memory, newest first via GET /history). Lets an
# agent see which knob combinations were tried recently — presets, pool
# sizes, expansion toggles — and what each run actually did (the retrieval
# echo), so it can tune hyperparameters instead of guessing blind.
_HISTORY: deque = deque(maxlen=50)


def _record_history(endpoint: str, body, retrieval: dict | None,
                    confidence: str, n_sources: int, t0: float,
                    timings: dict | None = None) -> None:
    # t0 is a time.perf_counter() reading (a duration, not a timestamp); "at"
    # stays on the wall clock because it IS a timestamp.
    #
    # `docs` and `seeds` are id LISTS the caller chose, not knobs — keeping
    # them would fill the rolling history with hashes nobody can read.
    knobs = {k: v for k, v in body.model_dump().items()
             if v is not None and k not in ("q", "include_text", "max_sources",
                                            "docs", "seeds")}
    _HISTORY.appendleft({
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "endpoint": endpoint,
        "q": body.q,
        "knobs": knobs,
        "retrieval": retrieval or {},
        "confidence": confidence,
        "sources": n_sources,
        "ms": int((time.perf_counter() - t0) * 1000),
        "timings": timings or {},
    })


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the heavy pipeline a single time at server startup.
    #
    # A build failure is REPORTED, not fatal. Letting it propagate kills the
    # process, and under a supervisor (the container entrypoint, or the
    # console's restart button) that becomes a crash loop where /health does
    # not answer at all — so the console spins with no diagnosis while the one
    # thing the operator needs, the actual exception, only exists in a log
    # nobody is looking at. The most common trigger is a setting the operator
    # just changed: a cross-encoder that cannot be downloaded, an embedding
    # model id with a typo, an index path that moved.
    #
    # The error is still an error: it is logged with its traceback, /health
    # reports not-ready WITH the message, and every retrieval endpoint answers
    # 503 carrying the same text. Nothing degrades silently and nothing falls
    # back to a different pipeline.
    _STATE["boot_error"] = None
    _STATE["warm_error"] = None
    _STATE["ready"] = False
    _STATE["started_at"] = time.time()
    try:
        cfg = load_config()
        # Stored BEFORE the build: the request guard takes its settings from it, so
        # a pipeline that fails to build is still guarded by the configured ones.
        _STATE["cfg"] = cfg
        _guard_settings()        # the guard refuses everything over a bad security.* value; this logs it too
        # Before the build: a bad profile is a boot error, so no pipeline serves without it.
        _STATE["profiles"] = checked_profiles(cfg)
        _STATE["rag"] = RAGPipeline.from_config(cfg)
        _STATE["cfg_path"] = cfg.project_root / "config.yaml"
        _STATE["generators"] = {}
        _STATE["ready"] = True
    except Exception as e:                       # noqa: BLE001 — reported below
        log.exception("query API failed to build its pipeline")
        _STATE["boot_error"] = f"{type(e).__name__}: {e}"
        _STATE["boot_traceback"] = traceback.format_exc()
    # Opt-in (retrieval.warm_on_boot): pay the embedder's and the in-process
    # cross-encoder's first-use cost now, so the first request is not the slow
    # one. No warm-up search: that touches the indexes, and a fresh install
    # without them must still boot healthy. A failure here is reported the same
    # way as a build failure, but the pipeline stays ready: /health carries
    # warm_error, and the first request that needs the model tries again, as
    # with the key off.
    if _STATE["ready"] and _STATE["cfg"].get("retrieval.warm_on_boot", False):
        rag = _STATE["rag"]
        try:
            rag.retriever.embedder.embed_query("warm-up")
            if rag.reranker.mode == "cross_encoder":
                # ponytail: a private call from the lifespan keeps src/retrieval byte-identical to what M1 measured; promote to Reranker.warm() in 0.34.
                rag.reranker._get_model().predict([("warm-up", "warm-up")])
        except Exception as e:                   # noqa: BLE001 — reported below
            log.exception("query API failed to warm its models")
            _STATE["warm_error"] = f"{type(e).__name__}: {e}"
    yield
    _STATE.clear()


app = FastAPI(title=QUERY_API_TITLE, version=PRODUCT_VERSION, lifespan=lifespan)
# The commit this process started from: the console compares it with the
# checkout to tell a service that needs a restart (None outside a git checkout).
_STARTED_COMMIT = (git_head() or {}).get("commit")


def _guard_settings() -> GuardSettings:
    """The request guard's settings, from the config the lifespan loaded (it runs
    before the first request). With none (config.yaml itself failed to load, or a
    test never entered the lifespan) the guard keeps its built-in defaults,
    loopback only, so /health can still report why the service is not ready."""
    cfg = _STATE.get("cfg") or Config({}, Path.cwd())
    own_port = urlsplit(cfg.get("webui.rag_api", "http://127.0.0.1:8051")).port or 8051
    settings = guard_settings(cfg, own_port=own_port)
    if settings.serve_only:
        check_serve_only_routes(cfg, ROUTE_PERMISSIONS)
    return settings


def _serve_only() -> bool:
    """Whether security.serve_only is on, by the settings the guard is enforcing: they are read
    once, so config.yaml may say something else by now."""
    settings = app.state.guard_settings
    return settings is not None and settings.serve_only


# Installed BEFORE the CORS middleware below, on purpose: Starlette runs the
# middleware added last outermost, so CORS wraps the guard and its refusals carry
# CORS headers. Without them the console page could not read a 401 from :8051.
install_guard(app, _guard_settings, guard_routes=True)

# The management web UI (manage_api.py, default :8052) calls this API from the
# browser; same-machine, different port = CORS. Only the origins the guard trusts
# (the console's, this service's, security.allowed_origins): not every local port.
install_cors(app, _guard_settings)


# The per-call citation audit on /query, /answer and /compare. A generation knob,
# so it stays out of _RETRIEVAL_FIELDS; retrieve_only and /compare mode search ignore it.
_AUDIT_MODE_HELP = ("Citation audit for this call: off | deterministic (free checks, no LLM) | gated "
                    "(LLM audit only when a check flags) | full (LLM audit on every cited answer). "
                    "Unset = the server's generation.audit_mode.")
# A named bundle of request fields (src/profiles.py). Never a retrieval field itself: each
# handler fills it in (_apply_profile) before _retrieval_kwargs reads the body.
_PROFILE_HELP = ("Named execution profile from GET /schema `profiles` (fast | balanced | strict as "
                 "shipped). Fields you set yourself win.")


class _NotesUnknown(BaseModel):
    """A request body that remembers the names of the fields it does not have. Names only:
    extra="allow" would also put their values in GET /history (model_dump) and let
    getattr(body, ...) in _apply_profile act on them."""
    _unknown: list[str] = PrivateAttr(default_factory=list)
    _harmless: ClassVar[frozenset[str]] = frozenset()       # names that are no field and no mistake

    @model_validator(mode="wrap")
    @classmethod
    def _note_unknown(cls, data: Any, handler: Any) -> Any:
        body = handler(data)
        if isinstance(data, dict):
            body._unknown = sorted(data.keys() - cls.model_fields.keys() - cls._harmless)
        return body


def _warnings(body: _NotesUnknown, route: str) -> list[str] | None:
    """The answer's `warnings`, or None: one for the body and one per /compare branch.
    repr() because a JSON name need not be valid text."""
    parts = [("", body), *((f" in branch {b.id!r}", b) for b in getattr(body, "branches", ()))]
    return [f"POST {route} does not take {', '.join(map(repr, part._unknown))}{where}: ignored. "
            "A coming release will refuse the request." for where, part in parts if part._unknown] or None


def _warns(route: str) -> Any:
    """Put _warnings() on whatever answer the route's handler returns, a 200 with an error included."""
    def wrap(handler: Any) -> Any:
        @functools.wraps(handler)
        def call(body):
            out = handler(body)
            if found := _warnings(body, route):
                if isinstance(out, dict):
                    out["warnings"] = found
                else:
                    out.warnings = found
            return out
        return call
    return wrap


class QueryIn(_NotesUnknown):
    q: str
    # Per-call override of rerank_top_k (how many reranked chunks reach the
    # LLM). Omit to use the config default / preset value.
    top_k: int | None = Field(default=None, ge=1, le=50)
    # Per-lane candidate-pool sizes fed INTO RRF fusion (before rerank). Bigger
    # = a wider net for that lane. dense = vector/semantic lane, sparse = BM25
    # keyword lane. Omit to use the preset / config default (20 each). These
    # govern what the reranker gets to choose from — the higher-leverage knobs.
    dense_top_k: int | None = Field(default=None, ge=1, le=200)
    sparse_top_k: int | None = Field(default=None, ge=1, le=200)
    # Named bundle from retrieval.presets. GET /schema returns the live names.
    # Unset = auto (code preset kicks in on code-intent queries when available).
    preset: str | None = None
    profile: str | None = Field(default=None, description=_PROFILE_HELP)
    # False suppresses the implicit code preset and gives comparison calls an
    # explicit config-only baseline.
    auto_preset: bool = True
    # Force HyDE on/off for this call (beats the preset value). Unset = default.
    hyde: bool | None = None
    # Add/skip the live-vault Omnisearch lane for this call. Unset = the
    # configured default (retrieval.omnisearch.enabled). Needs Obsidian open.
    omnisearch: bool | None = None
    # E2 small-to-big, per call (beats preset, beats config; unset = default):
    # parent_context swaps note chunks for their full section; neighbor_context
    # appends adjacent-page PDF chunks as marked supplementary sources.
    parent_context: bool | None = None
    neighbor_context: bool | None = None
    # HyPE lane (query→hypothetical-question matching; needs build_hype.py
    # to have populated the question collection — fails soft otherwise).
    hype: bool | None = None
    # Rerank method for this call: cross_encoder (local semantic model) | http
    # (configured external /v1/rerank service) | lexical (model-free) | none
    # (fused order as-is) | laya (EXPERIMENTAL fine-tuned scorer: refused unless
    # retrieval.laya.enabled, never swapped for another method).
    rerank: str | None = None
    # Ranking CRITERION for this call, in plain language: "prefer worked
    # procedures", "prefer primary sources over summaries". Applied only to the
    # text the reranker scores against, after retrieval has already built the
    # candidate pool — so it reweights results and can never remove any.
    # Ignored by rerank=lexical|none|laya (see the retrieval echo, which reports
    # whether it was actually applied). Pass "" to disable a configured
    # instruction for this call only.
    rerank_instruction: str | None = Field(default=None, max_length=2000)
    # How many fused candidates, best first, reach the reranker for this call
    # (0 = all; never below top_k; unset = the preset's, then
    # retrieval.rerank_pool). A row cut here cannot be returned. Part of the
    # retrieval key.
    rerank_pool: int | None = Field(default=None, ge=0, le=500)
    # Per-lane RRF fusion weights, e.g. {"sparse": 1.5, "hype": 0.5}. Merged
    # over the configured retrieval.lane_weights and over the preset's, lane
    # by lane — so setting one lane leaves the other eight where they were.
    # Every lane defaults to 1.0. A weight of 0 keeps the lane's candidates in
    # the pool for the reranker but drops its contribution to the fused order,
    # unless rerank_pool cuts them: a candidate found only by a zero-weighted
    # lane ranks last in the fused order.
    # Lanes: dense, sparse, dense_code, sparse_code, dense_scope, sparse_scope,
    # omnisearch, hype, routed. An unknown lane name is an error, not a no-op.
    lane_weights: dict[str, float] | None = None
    # Restrict this call to these lanes (see retrieve()): lanes outside the
    # list are not run at all. Restricts only — a conditional lane (code,
    # scope, omnisearch, hype, routed) still needs its own trigger. Unknown or
    # empty is an error.
    lanes: list[str] | None = None
    # Force the course/domain/tag metadata boost on or off for this call.
    metadata_boost: bool | None = None
    # Force the scope lanes (dense_scope / sparse_scope) on or off for this
    # call; the scope is still detected and echoed. Unset = retrieval.scope_lanes.
    scope_lanes: bool | None = None
    # At most this many chunks of one source file in the final list (0 = no
    # cap; unset = retrieval.max_per_file). Part of the retrieval key.
    max_per_file: int | None = Field(default=None, ge=0, le=50)
    # Query decomposition on or off for this call (one LLM call; LLM errors
    # are reported, never hidden). Unset = retrieval.decompose.enabled.
    decompose: bool | None = None
    # Post-rerank relevance gate for this call: chunks scoring below
    # gate_threshold are dropped BEFORE generation (and before parent/neighbor
    # expansion), and when none survive the answer is the fixed "nothing
    # relevant" reply with no LLM call. Unset = retrieval.relevance_gate.enabled.
    # The default scorer reads the reranker's own scores, so rerank=none is an
    # error here, not a pass-through.
    gate: bool | None = None
    # The gate's cutoff, in the scorer's own units (rerank_score = the active
    # reranker's scale, e.g. cross-encoder logits). Beats the configured one,
    # and sent alone it turns the gate on for this call. Finite numbers only:
    # inf or nan would keep or drop everything.
    gate_threshold: float | None = Field(default=None, allow_inf_nan=False)
    # The gate's scorer for this call: rerank_score | laya (EXPERIMENTAL, needs
    # retrieval.laya.enabled). Unset = retrieval.relevance_gate.scorer. A scorer
    # other than the configured one needs its own gate_threshold (thresholds
    # are in the scorer's units); sent alone it turns the gate on. An unknown
    # name is an error, not a no-op.
    gate_scorer: str | None = None
    # What generated chunks do in this call's retrieval (spec §5.1): drop or
    # route. off is config-only (retrieval.generated_mode), so a per-call off
    # is a 422 and no caller can bring generated text back as evidence. route
    # is a 409 while the store holds generated rows and no route pointer
    # sidecar is loaded. Unset = the configured mode.
    generated_mode: Literal["drop", "route"] | None = None
    # Restrict every lane to one file's primary chunks (any stored spelling of its
    # path; GET /outline lists the sources), and with pages = [first, last] to those
    # overlapping them. pages needs source_file. The echo's file_filter says whether
    # the store holds anything there (matched).
    source_file: str | None = None
    pages: list[int] | None = Field(None, min_length=2, max_length=2)
    # true = skip generation entirely; the response carries the reranked chunks
    # (with labels + text) and confidence "RETRIEVE_ONLY". No LLM involved, so
    # this works even when the generation proxy is down — the calling agent can
    # reason over the chunks itself.
    retrieve_only: bool = False
    # Attach up to N characters of each source's text to the response (0 = off
    # for /query with generation; retrieve_only defaults to 1200 if unset).
    include_text: int | None = Field(default=None, ge=0, le=6000)
    # Cap how many sources come back in the JSON. Omit to show every chunk
    # that reached the generator (i.e. it follows the effective top_k).
    max_sources: int | None = Field(default=None, ge=1)
    # The LLM's ANSWER budget for this call (output tokens). Unset = the config
    # default (generation.max_tokens, 2500). A provider's thinking_headroom is
    # added on top for a model that thinks, so its text alone can run past this;
    # generation.truncated means the combined budget ran out. No effect on
    # retrieval or retrieve_only calls — it only bounds generation.
    max_tokens: int | None = Field(default=None, ge=64, le=8192)
    audit_mode: Literal["off", "deterministic", "gated", "full"] | None = Field(
        default=None, description=_AUDIT_MODE_HELP)
    # Optional provider-registry override. Endpoint/key facts still come only
    # from config.yaml; a caller cannot inject an arbitrary URL or secret.
    provider: str | None = None
    model: str | None = None
    # How hard the model thinks, for this call (contract 2.6): a Claude model's effort, or
    # an OpenAI-compatible entry's reasoning_effort where its `reasoning_efforts` lists it.
    # One the backend does not take is an error that names the ones it does. Unset = the
    # config's generation.effort.
    effort: Literal[REASONING_EFFORTS] | None = None
    # /query/stream only: also send `stage` events (contract 2.6), e.g. {"stage": "checking"}
    # while the citation audit runs after the last delta. Off by default, so a client that
    # reads the 2.1 event list sees exactly that.
    progress: bool = False


class SearchIn(_NotesUnknown):
    q: str
    top_k: int | None = Field(default=None, ge=1, le=50)
    dense_top_k: int | None = Field(default=None, ge=1, le=200)
    sparse_top_k: int | None = Field(default=None, ge=1, le=200)
    preset: str | None = None
    profile: str | None = Field(default=None, description=_PROFILE_HELP)
    auto_preset: bool = True
    hyde: bool | None = None
    omnisearch: bool | None = None
    parent_context: bool | None = None
    neighbor_context: bool | None = None
    hype: bool | None = None
    # Rerank method for this call: cross_encoder | http | lexical | none | laya
    # (EXPERIMENTAL: refused unless retrieval.laya.enabled).
    # Unset = the configured retrieval.rerank_mode (cross_encoder).
    rerank: str | None = None
    # Ranking CRITERION for this call, in plain language: "prefer worked
    # procedures", "prefer primary sources over summaries". Applied only to the
    # text the reranker scores against, after retrieval has already built the
    # candidate pool — so it reweights results and can never remove any.
    # Ignored by rerank=lexical|none|laya (see the retrieval echo, which reports
    # whether it was actually applied). Pass "" to disable a configured
    # instruction for this call only.
    rerank_instruction: str | None = Field(default=None, max_length=2000)
    # How many fused candidates reach the reranker, as on /query.
    rerank_pool: int | None = Field(default=None, ge=0, le=500)
    # Per-lane RRF fusion weights, e.g. {"sparse": 1.5, "hype": 0.5}. Merged
    # over the configured retrieval.lane_weights and over the preset's, lane
    # by lane — so setting one lane leaves the other eight where they were.
    # Every lane defaults to 1.0. A weight of 0 keeps the lane's candidates in
    # the pool for the reranker but drops its contribution to the fused order,
    # unless rerank_pool cuts them: a candidate found only by a zero-weighted
    # lane ranks last in the fused order.
    # Lanes: dense, sparse, dense_code, sparse_code, dense_scope, sparse_scope,
    # omnisearch, hype, routed. An unknown lane name is an error, not a no-op.
    lane_weights: dict[str, float] | None = None
    # Restrict this call to these lanes (see retrieve()): lanes outside the
    # list are not run at all. Restricts only — a conditional lane (code,
    # scope, omnisearch, hype, routed) still needs its own trigger. Unknown or
    # empty is an error.
    lanes: list[str] | None = None
    # Force the course/domain/tag metadata boost on or off for this call.
    metadata_boost: bool | None = None
    # Force the scope lanes (dense_scope / sparse_scope) on or off for this
    # call; the scope is still detected and echoed. Unset = retrieval.scope_lanes.
    scope_lanes: bool | None = None
    # At most this many chunks of one source file in the final list (0 = no
    # cap; unset = retrieval.max_per_file). Part of the retrieval key.
    max_per_file: int | None = Field(default=None, ge=0, le=50)
    # Query decomposition on or off for this call (one LLM call; LLM errors
    # are reported, never hidden). Unset = retrieval.decompose.enabled.
    decompose: bool | None = None
    # Post-rerank relevance gate, as on /query: drops chunks scoring below
    # gate_threshold before they are returned (and before parent/neighbor
    # expansion). Unset = retrieval.relevance_gate.enabled. The default scorer
    # reads the reranker's own scores, so rerank=none is an error here.
    gate: bool | None = None
    # The gate's cutoff in the scorer's own units; sent alone it turns the gate
    # on for this call. Finite numbers only.
    gate_threshold: float | None = Field(default=None, allow_inf_nan=False)
    # The gate's scorer for this call (rerank_score | laya), as on /query.
    gate_scorer: str | None = None
    # drop or route, as on /query: off is config-only, so a per-call off is a 422.
    generated_mode: Literal["drop", "route"] | None = None
    # One file's primary chunks, optionally within pages = [first, last], as on /query.
    source_file: str | None = None
    pages: list[int] | None = Field(None, min_length=2, max_length=2)
    include_text: int = Field(default=1200, ge=0, le=6000)
    max_sources: int | None = Field(default=None, ge=1)


class CitationOut(BaseModel):
    n: int
    label: str
    # The citation audit's LLM verdict; None when the audit's LLM pass did not run
    # or gave no readable verdict for this citation.
    supported: bool | None = None


class FoundViaOut(BaseModel):
    id: str          # the generated chunk (a map) that routed this source
    label: str       # that map's file label


class SourceOut(BaseModel):
    # Stable evidence id for overlap/follow-up lookup. Parent-expanded
    # sections use ``parent:<parent_id>`` so two branches are compared by the
    # text they actually received, not by whichever child chunk found it.
    id: str
    # Original retrieval id that produced this evidence. It differs from id
    # for parent-context expansion and live-vault evidence.
    origin_id: str
    # False for live Omnisearch excerpts, which are not records in Chroma or
    # the parent sidecar and therefore cannot be served by GET /chunks/{id}.
    lookup_available: bool = True
    n: int
    label: str
    cited: bool
    live: bool = False            # came from the live-vault (Omnisearch) lane
    score: float | None = None    # fused / rerank score, for agent triage
    text: str | None = None       # present when include_text > 0
    # authored | source | generated, by the one rule (src/utils/provenance.py).
    # None only for a doc no pipeline path stamped.
    provenance: str | None = None
    # Under generated_mode route: the maps whose cites brought this source into
    # the pool (spec §5.4). [] for every other source.
    found_via: list[FoundViaOut] = []


class QueryOut(BaseModel):
    answer: str
    confidence: str
    citations: list[CitationOut]
    sources: list[SourceOut]
    # Echo of what actually ran: preset, effective top_k, hyde_used, etc.
    retrieval: dict[str, Any] = Field(default_factory=dict)
    generation: dict[str, Any] = Field(default_factory=dict)
    # The verification pass's {overall, verdicts}; None when it did not run.
    verification: dict[str, Any] | None = None
    # The citation audit (the call's audit_mode, else generation.audit_mode); None when its
    # mode is off or no source reached the generator.
    audit: dict[str, Any] | None = None
    # Names the request fields this route does not have, which were ignored; None when there were none.
    warnings: list[str] | None = None


class CompareBranchIn(_NotesUnknown):
    """One branch of a query comparison tree."""
    # What GET /compare/options adds for its reader: its branches post as they are.
    _harmless: ClassVar[frozenset[str]] = frozenset({"note", "available", "unavailable_reason", "efforts"})

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    label: str | None = Field(default=None, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=50)
    dense_top_k: int | None = Field(default=None, ge=1, le=200)
    sparse_top_k: int | None = Field(default=None, ge=1, le=200)
    preset: str | None = None
    # Its retrieval keys only: the tree's audit_mode governs generation.
    profile: str | None = Field(default=None, description=_PROFILE_HELP)
    auto_preset: bool = True
    hyde: bool | None = None
    omnisearch: bool | None = None
    parent_context: bool | None = None
    neighbor_context: bool | None = None
    hype: bool | None = None
    rerank: str | None = None
    rerank_instruction: str | None = Field(default=None, max_length=2000)
    # How many fused candidates reach the reranker, as on /query. Part of the
    # retrieval key, so branches that differ only by it do not share evidence.
    rerank_pool: int | None = Field(default=None, ge=0, le=500)
    lane_weights: dict[str, float] | None = None
    lanes: list[str] | None = None
    metadata_boost: bool | None = None
    scope_lanes: bool | None = None
    # At most this many chunks of one source file in the final list (0 = no
    # cap; unset = retrieval.max_per_file). Part of the retrieval key.
    max_per_file: int | None = Field(default=None, ge=0, le=50)
    # Query decomposition on or off for this call (one LLM call; LLM errors
    # are reported, never hidden). Unset = retrieval.decompose.enabled.
    decompose: bool | None = None
    # The relevance gate (see QueryIn). Part of the retrieval key, so branches
    # that differ only by gate do not share one evidence set.
    gate: bool | None = None
    gate_threshold: float | None = Field(default=None, allow_inf_nan=False)
    gate_scorer: str | None = None
    # drop or route, as on /query. Part of the retrieval key, so branches that
    # differ only by mode do not share one evidence set.
    generated_mode: Literal["drop", "route"] | None = None
    # One file's primary chunks, optionally within pages, as on /query. Part of the
    # retrieval key.
    source_file: str | None = None
    pages: list[int] | None = Field(None, min_length=2, max_length=2)
    provider: str | None = None
    model: str | None = None


# Branch caps live here so /schema and /compare/options can publish the REAL
# numbers. They used to exist three times: a pydantic Field, an inline check,
# and a sentence of English in the schema — which is exactly the shape of a
# limit that drifts out of sync with what the endpoint actually enforces.
_BRANCH_MIN = 2
_BRANCH_MAX = 6
# Generated branches each cost a full LLM call, so the query mode is tighter.
_BRANCH_MAX_QUERY = 3


class CompareIn(_NotesUnknown):
    q: str = Field(min_length=1)
    mode: Literal["search", "query"] = "search"
    branches: list[CompareBranchIn] = Field(min_length=_BRANCH_MIN,
                                            max_length=_BRANCH_MAX)
    include_text: int = Field(default=900, ge=0, le=6000)
    max_sources: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=64, le=8192)
    audit_mode: Literal["off", "deterministic", "gated", "full"] | None = Field(
        default=None, description=_AUDIT_MODE_HELP)


class _NavigatorWalk(BaseModel):
    """The Navigator walk switches, shared by /graph/expand and /evidence_pack."""
    bridges: bool | None = None                 # None = graph.bridges
    cross_canvas: bool | None = None            # None = graph.cross_canvas
    wikilinks: bool | None = None               # None = graph.wikilinks
    direction: Literal["both", "up", "down"] | None = None              # None = graph.direction
    # None = graph.edge_types; a blank label is a 422 here, before any seeding
    edge_types: list[Annotated[str, Field(pattern=r"\S")]] | None = Field(default=None, min_length=1, max_length=20)


class GraphExpandIn(_NotesUnknown, _NavigatorWalk):
    """Graph RAG traversal. This is human-in-the-loop option (c): retrieval
    with NO generation at all."""
    # Exactly one of q / seeds. Supplying both is a 400, not a silent
    # precedence rule that would quietly ignore half the request.
    q: str | None = None
    seeds: list[str] | None = Field(default=None, max_length=50)
    depth: int | None = Field(default=None, ge=0, le=5)
    max_per_hop: int | None = Field(default=None, ge=1, le=50)
    max_total: int | None = Field(default=None, ge=1, le=500)
    seed_top_k: int | None = Field(default=None, ge=1, le=50)
    # Reranker used to ORDER query-seeded seeds. Ignored when `seeds` is
    # given — those already carry the order the caller saw.
    rerank: str | None = None
    include_text: int = Field(default=1200, ge=0, le=6000)


class AnswerIn(_NotesUnknown):
    """Generation over a CALLER-SUPPLIED document set — human-in-the-loop
    options (a) and (b). (a) merge: pass the previous result's ids plus the
    graph's. (b) graph only: pass just the graph's. Same call, different list,
    so the server holds no session state and the console owns "the previous
    stack"."""
    q: str = Field(min_length=1)
    docs: list[str] = Field(min_length=1, max_length=100)
    provider: str | None = None
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=64, le=8192)
    effort: Literal[REASONING_EFFORTS] | None = None   # as QueryIn.effort
    audit_mode: Literal["off", "deterministic", "gated", "full"] | None = Field(
        default=None, description=_AUDIT_MODE_HELP)
    # No retrieval runs here, so a profile gives /answer its audit_mode alone.
    profile: str | None = Field(default=None, description=_PROFILE_HELP)
    include_text: int | None = Field(default=None, ge=0, le=6000)
    max_sources: int | None = Field(default=None, ge=1)


class EvidencePackIn(SearchIn, _NavigatorWalk):
    """One call for a multi-part question: the retrieval body (q is the question),
    plus sub-questions and an optional graph walk. No LLM runs."""
    sub_questions: list[str] | None = Field(default=None, min_length=1)   # None = q alone
    graph: bool = False                         # true = walk too; needs graph.enabled
    min_score: float | None = Field(default=None, allow_inf_nan=False)    # None = evidence_pack.min_score
    include_text: int | None = Field(default=None, ge=0, le=6000)         # None = evidence_pack.include_text
    depth: int | None = Field(default=None, ge=0, le=5)
    max_per_hop: int | None = Field(default=None, ge=1, le=50)
    max_total: int | None = Field(default=None, ge=1, le=500)
    seed_top_k: int | None = Field(default=None, ge=1, le=50)


class ConfigIn(BaseModel):
    rerank_top_k: int | None = Field(default=None, ge=1, le=50)
    dense_top_k: int | None = Field(default=None, ge=1, le=200)
    sparse_top_k: int | None = Field(default=None, ge=1, le=200)
    use_hyde: bool | None = None
    # Toggle the live-vault lane default. LIVE-ONLY (not persisted to yaml —
    # flip retrieval.omnisearch.enabled in config.yaml by hand to make it stick).
    use_omnisearch: bool | None = None
    # true = also rewrite config.yaml (comment-preserving) so the new values
    # survive a restart. The safe default is false: persistence is a mutation
    # and callers must opt in only with operator authorization.
    persist: bool = False


def _rag() -> RAGPipeline:
    """The warm pipeline, or a 503 that says why there isn't one.

    Without this the boot error surfaced as `KeyError: 'rag'` on every call —
    technically an error, but one that names the dict key instead of the model
    that failed to load.
    """
    rag = _STATE.get("rag")
    if rag is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "query API is not ready",
                "reason": _STATE.get("boot_error")
                          or "the pipeline is still loading (indexes + models)",
                "hint": "GET /health reports readiness; the console's Settings "
                        "tab and GET /api/service/log (:8052) show the startup "
                        "log.",
            },
        )
    return rag


def _label_for(doc) -> str:
    return Generator._source_label(doc.metadata, getattr(doc, "source_label", "") or "source")


def _doc_score(doc) -> float | None:
    s = getattr(doc, "rerank_score", None)
    if s is None:
        s = getattr(doc, "score", None)
    try:
        return round(float(s), 4) if s is not None else None
    except (TypeError, ValueError):
        return None


def _sources_out(
    docs, citations, include_text: int, cap: int | None
) -> list[SourceOut]:
    cited_nums = {c.number for c in citations}
    label_by_n = {c.number: c.source_label for c in citations}
    out: list[SourceOut] = []
    for i, doc in enumerate(docs[: cap or len(docs)], start=1):
        origin_id = str(doc.id)
        parent_id = str(
            (getattr(doc, "debug", {}) or {}).get("parent_swap") or ""
        )
        live = bool(doc.metadata.get("live"))
        if parent_id:
            evidence_id = f"parent:{parent_id}"
        elif live:
            # Omnisearch ids contain vault paths (including '/'), and excerpts
            # are query-shaped rather than indexed records. Use a safe content
            # identity for comparison while making lookup support explicit.
            digest = hashlib.sha256(
                f"{origin_id}\0{doc.text}".encode("utf-8")
            ).hexdigest()[:20]
            evidence_id = f"live:{digest}"
        else:
            evidence_id = origin_id
        text = None
        if include_text:
            t = (doc.text or "").strip()
            text = t if len(t) <= include_text else t[: include_text - 1].rstrip() + "…"
        out.append(
            SourceOut(
                id=evidence_id,
                origin_id=origin_id,
                lookup_available=not live,
                n=i,
                label=label_by_n.get(i, _label_for(doc)),
                cited=(i in cited_nums),
                live=live,
                score=_doc_score(doc),
                text=text,
                provenance=(getattr(doc, "debug", {}) or {}).get("provenance"),
                found_via=(getattr(doc, "debug", {}) or {}).get("found_via") or [],
            )
        )
    return out


# EVERY per-call retrieval knob must be listed here. This tuple is hand
# enumerated, so a field added to the models above and forgotten here is
# accepted by the API, echoed back, and then silently ignored — which is
# exactly how rerank_instruction was lost for a whole release.
_RETRIEVAL_FIELDS = (
    "preset", "auto_preset", "top_k", "dense_top_k", "sparse_top_k",
    "hyde", "omnisearch", "parent_context", "neighbor_context", "hype",
    "rerank", "rerank_instruction", "lane_weights", "lanes", "metadata_boost",
    "scope_lanes", "gate", "gate_threshold", "gate_scorer", "max_per_file", "decompose",
    "generated_mode", "source_file", "pages", "rerank_pool",
)
# The walk knobs /evidence_pack hands RAGPipeline.graph_search (its WALK_KEYS).
_WALK_FIELDS = ("depth", "max_per_hop", "max_total", "seed_top_k", "bridges",
                "cross_canvas", "wikilinks", "direction", "edge_types")
# The knobs security.serve_only keeps off: each is a model call made for every search.
_SERVE_ONLY_OFF = ("hyde", "decompose")


def _retrieval_kwargs(body: BaseModel) -> dict[str, Any]:
    """Extract only per-call search knobs from any request/branch model."""
    knobs = {name: getattr(body, name) for name in _RETRIEVAL_FIELDS}
    if _serve_only():       # False, not None: an unset knob follows the preset, then the config
        knobs.update(dict.fromkeys(_SERVE_ONLY_OFF, False))
    return knobs


def _audit_kwargs(mode: str | None) -> dict[str, str]:
    """generate()'s audit_mode keyword, only when the call set one: unset leaves the
    configured mode, and generator stand-ins written before 0.33 take no such keyword."""
    return {} if mode is None else {"audit_mode": mode}


def checked_profiles(cfg: Config) -> dict[str, dict]:
    """The configured profiles (src/profiles.load_profiles), each bundle checked as a call
    sending it would be (QueryIn) and kept as validated, since model_copy(update=...) in
    _apply_profile coerces nothing. A bad value is a ValueError naming profiles.<name>.<field>.
    The lifespan and `main.py query --profile` both take their profiles from here."""
    profiles = load_profiles(cfg)
    for name, bundle in profiles.items():
        try:
            checked = QueryIn(q="x", **bundle)
        except ValidationError as e:
            raise ValueError("; ".join(
                f"profiles.{name}.{'.'.join(map(str, err['loc']))}: {err['msg']}"
                for err in e.errors())) from e
        # What QueryIn's types let through but every call taking the profile then refuses, by
        # the reranker's, retrieve()'s and the gate's own sets; rerank spelt as GET /schema lists it.
        where = f"profiles.{name}"
        if checked.rerank is not None and checked.rerank not in RERANK_MODES:
            raise ValueError(f"{where}.rerank: unknown rerank mode {checked.rerank!r}; "
                             f"use one of {', '.join(RERANK_MODES)}")
        _clean_lane_set(checked.lanes, f"{where}.lanes")
        _clean_lane_weights(checked.lane_weights, f"{where}.lane_weights")
        if checked.gate_scorer is not None and checked.gate_scorer not in GATE_SCORERS:
            raise ValueError(f"{where}.gate_scorer: unknown gate scorer {checked.gate_scorer!r}; "
                             f"use one of {', '.join(GATE_SCORERS)}")
        profiles[name] = {key: getattr(checked, key) for key in bundle}
    return profiles


def _apply_profile(body: Any) -> tuple[Any, dict | None]:
    """The body with its named profile filled in, and the echo {name, applied}; (body,
    None) when it names none. Only the fields the caller left unset and this model has are
    filled, so an explicit field beats the profile, and the profile beats the preset (the
    pipeline applies a preset only under fields that reach it unset). An unknown name is a
    KeyError listing the loaded ones, which each endpoint refuses as an unknown preset. So is a
    call that asks for a knob security.serve_only keeps off; a profile's own is left out."""
    off = _SERVE_ONLY_OFF if _serve_only() else ()
    for name in off:
        if getattr(body, name, None):         # /answer's model has neither
            raise KeyError(f"{name} is off on this server: security.serve_only in config.yaml keeps "
                           "HyDE and query decomposition off. Leave it out, or send false")
    if body.profile is None:
        return body, None
    profiles = _STATE.get("profiles", {})     # the lifespan loads them before the pipeline
    if body.profile not in profiles:
        raise KeyError(f"Unknown profile {body.profile!r}. Available: {sorted(profiles)}")
    fields_set = body.model_fields_set
    # The gate's own rule (RelevanceGate.is_on): a per-call threshold or scorer that is not
    # null turns it on, so a profile's gate: false would switch it back off unseen. gate then
    # stays unset and the gate's rules decide. /answer's model has neither field.
    if getattr(body, "gate_threshold", None) is not None or getattr(body, "gate_scorer", None) is not None:
        fields_set = fields_set | {"gate"}
    model_fields = set(type(body).model_fields).difference(off)
    if getattr(body, "retrieve_only", False):   # generates nothing: as on /search, no audit_mode
        model_fields.discard("audit_mode")
    applied = fill(profiles[body.profile], fields_set, model_fields)
    return body.model_copy(update=applied), {"name": body.profile, "applied": applied}


def _retrieval_cache_key(branch: CompareBranchIn) -> str:
    """Stable key used to share evidence across provider-only branches."""
    return json.dumps(
        _retrieval_kwargs(branch), sort_keys=True, separators=(",", ":"))


def _provider_catalog() -> list[dict[str, Any]]:
    """Configured generation backends without secret values."""
    cfg = _STATE["cfg"]
    rows: list[dict[str, Any]] = []
    for name, raw_spec in (cfg.get("providers", {}) or {}).items():
        if name in LLMClient.RESERVED_PROVIDERS:
            continue
        spec = raw_spec or {}
        env_name = spec.get("api_key_env")
        key = os.environ.get(str(env_name), "") if env_name else ""
        prefix = str(spec.get("api_key_prefix") or "")
        key_present = bool(key) if env_name else True
        key_compatible = (not prefix or key.startswith(prefix)) if key_present else None
        optional = bool(spec.get("api_key_optional"))
        available = bool(
            (not env_name)
            or (not key_present and optional)
            or (key_present and key_compatible is not False)
        )
        rows.append({
            "name": name,
            "label": spec.get("label") or name,
            "description": spec.get("description"),
            "kind": spec.get("kind", "openai"),
            "base_url": spec.get("base_url"),
            "model": spec.get("model"),
            "api_key_env": env_name,
            "key_optional": optional,
            "key_present": key_present,
            "key_compatible": key_compatible,
            "available": available,
            # the levels its default model takes (QueryIn.effort)
            "efforts": efforts_for(spec.get("kind", "openai"), str(spec.get("model") or ""),
                                   spec.get("reasoning_efforts")),
        })
    return rows


def _registry_models(name: str, raw: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """A providers: entry's optional `models:` list (contract 2.2: model id
    strings or {id, label?, note?} mappings) as [{id, label, note}], plus what
    is wrong with it: a bad item is reported, never dropped without a word."""
    if raw is None:
        return [], []
    where = f"providers.{name}.models"
    if not isinstance(raw, list):
        return [], [f"{where} must be a list of model ids or {{id, label, note}} "
                    f"entries, got {type(raw).__name__}"]
    models: list[dict[str, Any]] = []
    problems: list[str] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if isinstance(item, str):
            item = {"id": item}
        mid = item.get("id") if isinstance(item, dict) else None
        if not isinstance(mid, str) or not mid.strip():
            problems.append(f"{where}[{i}]: expected a model id, or a mapping with a "
                            f"non-empty id")
            continue
        mid = mid.strip()
        label, note = item.get("label"), item.get("note")
        if not all(v is None or isinstance(v, str) for v in (label, note)):
            problems.append(f"{where}[{i}] ({mid}): label and note must be strings")
            continue
        if mid in seen:
            problems.append(f"{where}[{i}]: {mid} is listed twice")
            continue
        seen.add(mid)
        models.append({"id": mid, "label": (label or "").strip() or None, "note": note})
    return models, problems


def _generator_for(provider: str | None, model: str | None,
                   effort: str | None = None) -> Generator:
    """Resolve a configured backend for one request, cached by backend/model/effort. An
    effort alone keeps the running backend and model."""
    default = _rag().generator
    if not provider and not model and not effort:
        return default

    backend = provider or getattr(default.llm, "backend", default.llm.provider)
    if effort and not provider and not model:
        model = default.llm.model
    catalog = {row["name"]: row for row in _provider_catalog()}
    row = catalog.get(backend)
    if row and row["key_present"] and row["key_compatible"] is False:
        raise ValueError(
            f"Provider {backend!r} has the wrong API-key type in "
            f"{row['api_key_env']}; replace it with the key type documented "
            "for that provider.")
    if row and not row["available"]:
        raise ValueError(
            f"Provider {backend!r} is missing its required "
            f"{row['api_key_env']} secret.")

    key = (backend, model or "", effort or "")
    cache = _STATE.setdefault("generators", {})
    if key not in cache:
        llm = LLMClient.from_provider_override(
            _STATE["cfg"], backend, model=model, role="generation", effort=effort)
        cache[key] = Generator.from_config(_STATE["cfg"], llm)
    return cache[key]


def _body_generator(body: Any) -> Generator:
    """_generator_for() for a /query, /query/stream or /answer body; effort goes along only
    when the call set one."""
    if body.effort:
        return _generator_for(body.provider, body.model, body.effort)
    return _generator_for(body.provider, body.model)


def _generation_out(generator: Generator, usage: dict | None = None) -> dict[str, Any]:
    llm = generator.llm
    return {
        "backend": getattr(llm, "backend", llm.provider),
        "protocol": llm.provider,
        "model": llm.model,
        "usage": usage,
    }


def _put_confidence_note(generation: dict[str, Any], ans: Any) -> None:
    """Say why `confidence` is lower than the model's own level, when
    provenance.generated_only_confidence capped it. Absent otherwise, so a
    response is unchanged while the cap is off. getattr: the answer is
    duck-typed here, and a stand-in without the field has nothing to say."""
    note = getattr(ans, "confidence_note", None)
    if note:
        generation["confidence_note"] = note


def _put_served(generation: dict[str, Any], ans: Any) -> None:
    """Who wrote a generated answer and whether it is whole. `model` stays the
    model asked for; served_model is the one that answered (the server-side refusal
    fallback, or a routing proxy, can change it), null when no model was called (the
    fixed answer when no source reached the generator), with fallback {from, to}
    when the fallback answered, else null. stop_reason is the provider's, in
    Anthropic's names; truncated is true when the answer stopped at max_tokens: cut
    off, not finished. getattr: the answer is duck-typed here."""
    generation["served_model"] = getattr(ans, "served_model", None)
    generation["fallback"] = getattr(ans, "fallback", None)
    generation["stop_reason"] = getattr(ans, "stop_reason", None)
    generation["truncated"] = generation["stop_reason"] == "max_tokens"
    # How many retrieved sources generation.max_context_chars cut to fit (the
    # lowest-ranked ones): null when the cap is off, else a count, 0 included. Without
    # it an answer built from fewer sources than were retrieved reads as built from all.
    generation["sources_dropped"] = getattr(ans, "sources_dropped", None)


def _comparison_summary(branches: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare membership/ranks only; score scales differ across rerank modes."""
    good = [b for b in branches
            if not b.get("retrieval_error") and b.get("sources") is not None]
    ids_by_branch = {
        b["id"]: [str(s["id"]) for s in b.get("sources", [])]
        for b in good
    }
    origin_ids_by_branch = {
        b["id"]: [
            str(s.get("origin_id") or s["id"]) for s in b.get("sources", [])
        ]
        for b in good
    }
    membership: dict[str, list[str]] = {}
    ranks: dict[str, dict[str, int]] = {}
    ordered_ids: list[str] = []
    for branch_id, ids in ids_by_branch.items():
        for rank, source_id in enumerate(ids, start=1):
            if source_id not in membership:
                membership[source_id] = []
                ordered_ids.append(source_id)
            membership[source_id].append(branch_id)
            ranks.setdefault(source_id, {})[branch_id] = rank

    branch_ids = list(ids_by_branch)
    common = [
        source_id for source_id in ordered_ids
        if len(membership[source_id]) == len(branch_ids)
    ] if branch_ids else []
    unique = {
        branch_id: [
            source_id for source_id in ids
            if len(membership.get(source_id, [])) == 1
        ]
        for branch_id, ids in ids_by_branch.items()
    }
    pairwise = []
    for i, left in enumerate(branch_ids):
        for right in branch_ids[i + 1:]:
            left_ids, right_ids = ids_by_branch[left], ids_by_branch[right]
            depth = min(len(left_ids), len(right_ids))
            left_at_k, right_at_k = set(left_ids[:depth]), set(right_ids[:depth])
            overlap = len(left_at_k & right_at_k)
            union = left_at_k | right_at_k
            pairwise.append({
                "left": left,
                "right": right,
                "depth": depth,
                "overlap": overlap,
                "overlap_rate": round(overlap / depth, 4) if depth else None,
                "jaccard": round(overlap / len(union), 4) if union else None,
            })
    rank_spread = {
        source_id: {
            "ranks": by_branch,
            "spread": max(by_branch.values()) - min(by_branch.values()),
        }
        for source_id, by_branch in ranks.items()
        if len(by_branch) > 1
    }
    origin_membership: dict[str, list[str]] = {}
    origin_ranks: dict[str, dict[str, int]] = {}
    for branch_id, ids in origin_ids_by_branch.items():
        for rank, source_id in enumerate(ids, start=1):
            origin_membership.setdefault(source_id, []).append(branch_id)
            origin_ranks.setdefault(source_id, {})[branch_id] = rank
    return {
        "successful_branches": branch_ids,
        "common_source_ids": common,
        "unique_source_ids": unique,
        "membership": membership,
        "ranks": ranks,
        "rank_spread": rank_spread,
        "pairwise": pairwise,
        "origin_membership": origin_membership,
        "origin_ranks": origin_ranks,
        "note": "Primary overlap follows effective evidence ids; origin_* "
                "retains the indexed child identities. Raw scores are "
                "intentionally not compared because cross-encoder logits, "
                "lexical scores and fused RRF scores use different scales.",
    }


def _current_config() -> dict[str, Any]:
    rag = _rag()
    omni = rag.retriever.omnisearch
    return {
        "rerank_top_k": rag.rerank_top_k,
        "dense_top_k": rag.retriever.dense_top_k,
        "sparse_top_k": rag.retriever.sparse_top_k,
        "use_hyde": rag.hyde.enabled and not _serve_only(),
        "reranker": {
            "mode": rag.reranker.mode,
            "model": rag.reranker.model_name,
            "max_length": rag.reranker.max_length,
            "instruction": rag.reranker.instruction,
            "instruction_format": rag.reranker.instruction_format,
        },
        "generation": _generation_out(rag.generator),
        "omnisearch": {
            "configured": omni is not None,
            "enabled": bool(omni.enabled) if omni else False,
            "base_url": omni.base_url if omni else None,
        },
        "presets": rag.presets,
    }


@app.get("/health")
def health() -> dict:
    """Readiness, and — when it is not ready — WHY.

    `ready` keeps its original boolean meaning, so existing probes are
    unaffected. `state` distinguishes the two not-ready cases that used to look
    identical from outside: still loading (wait) versus failed to build (act).
    """
    ready = bool(_STATE.get("ready", False))
    err = _STATE.get("boot_error")
    out: dict = {
        "ready": ready,
        "state": "ready" if ready else ("failed" if err else "loading"),
        "uptime_s": int(time.time() - _STATE["started_at"])
                    if _STATE.get("started_at") else None,
        "version": PRODUCT_VERSION,
        "commit": _STARTED_COMMIT,
        # retrieval.warm_on_boot's load failed (the service still serves); else null
        "warm_error": _STATE.get("warm_error"),
        "serve_only": _serve_only(),            # true: read routes only, and no console
    }
    if ready:
        # retrieval.generated_mode as the pipeline resolved it (spec §5.1).
        out["generated_mode"] = getattr(_STATE.get("rag"), "generated_mode", None)
        # Generated ids in the store vs in the route sidecar (spec §5.4):
        # {generated_rows, with_pointers, sidecar}; None = not computed.
        out["route"] = getattr(_STATE.get("rag"), "route_coverage", None)
    if err:
        out["error"] = err
        if err.startswith(f"{UnstampedProvenanceError.__name__}:"):   # boot_error's own format
            out["hint"] = ("stored rows are not stamped with the provenance the rule "
                           "gives them: read the error field for the "
                           "stamp-provenance fix")
        elif err.startswith(f"{RouteUnavailableError.__name__}:"):
            out["hint"] = ("build the route sidecar: python main.py route-pointers, or "
                           "the route_pointers job, then restart :8051")
        else:
            out["hint"] = ("the pipeline could not be built with the current "
                           "config — check the model ids and index paths that "
                           "were changed most recently")
    return out


@app.get("/config")
def get_config() -> dict:
    return _current_config()


@app.post("/config")
def set_config(body: ConfigIn) -> dict:
    """Change retrieval defaults on the WARM pipeline — no restart needed."""
    rag = _rag()
    if body.rerank_top_k is not None:
        rag.rerank_top_k = body.rerank_top_k
    if body.dense_top_k is not None:
        rag.retriever.dense_top_k = body.dense_top_k
    if body.sparse_top_k is not None:
        rag.retriever.sparse_top_k = body.sparse_top_k
    if body.use_hyde is not None:
        rag.hyde.enabled = body.use_hyde
    if body.use_omnisearch is not None and rag.retriever.omnisearch is not None:
        rag.retriever.omnisearch.enabled = body.use_omnisearch

    persisted: list[str] = []
    if body.persist:
        try:
            persisted = persist_config_values(
                _STATE["cfg_path"],
                {
                    "rerank_top_k": body.rerank_top_k,
                    "dense_top_k": body.dense_top_k,
                    "sparse_top_k": body.sparse_top_k,
                    "use_hyde": body.use_hyde,
                },
            )
        except ValueError as e:
            return {"ok": False, "error": str(e), "effective": _current_config()}

    return {"ok": True, "persisted": persisted, "effective": _current_config()}


@app.post("/query", response_model=QueryOut)
@_warns("/query")
def query(body: QueryIn) -> QueryOut:
    rag = _rag()
    t0 = time.perf_counter()
    try:
        body, profile = _apply_profile(body)
    except KeyError as e:                       # refused as an unknown preset is below
        return QueryOut(answer=f"Bad request: {e.args[0]}",
                        confidence="ERROR", citations=[], sources=[])

    # ---- retrieval-only fast path: no LLM, works with the proxy down ----
    if body.retrieve_only:
        try:
            docs, info = rag.search(body.q, **_retrieval_kwargs(body))
        except (KeyError, ValueError) as e:
            return QueryOut(answer=f"Bad request: {e.args[0]}",
                            confidence="ERROR", citations=[], sources=[])
        except RerankerExecutionError as e:
            return QueryOut(answer=f"Reranking failed: {e}",
                            confidence="ERROR", citations=[], sources=[])
        except RouteUnavailableError as e:
            raise HTTPException(status_code=409, detail={"error": str(e)}) from e
        except Exception as e:
            return QueryOut(
                answer=f"Retrieval failed ({type(e).__name__}: {e})",
                confidence="ERROR", citations=[], sources=[])
        if profile:
            info["profile"] = profile
        return _retrieve_only_out(body, docs, info, t0)

    # ---- full path: retrieve first, then grounded generation ----
    # Keeping the phases separate means a provider/key failure can still return
    # the exact evidence that was successfully retrieved.
    try:
        docs, info = rag.search(body.q, **_retrieval_kwargs(body))
    except (KeyError, ValueError) as e:
        # Unknown preset name — tell the caller what IS available.
        return QueryOut(
            answer=f"Bad request: {e.args[0]}",
            confidence="ERROR",
            citations=[],
            sources=[],
        )
    except RerankerExecutionError as e:
        return QueryOut(
            answer=f"Reranking failed: {e}",
            confidence="ERROR",
            citations=[],
            sources=[],
        )
    except RouteUnavailableError as e:
        raise HTTPException(status_code=409, detail={"error": str(e)}) from e
    except Exception as e:
        return QueryOut(
            answer=f"Retrieval failed ({type(e).__name__}: {e})",
            confidence="ERROR",
            citations=[],
            sources=[],
        )
    if profile:
        info["profile"] = profile

    try:
        generator = _body_generator(body)
    except Exception as e:
        backend = (
            body.provider
            or getattr(rag.generator.llm, "backend", rag.generator.llm.provider)
        )
        generation = {
            "backend": backend,
            "model": body.model,
            "error": str(e),
        }
        return QueryOut(
            answer=f"Generation configuration failed: {e}",
            confidence="ERROR",
            citations=[],
            sources=_sources_out(
                docs, [], body.include_text or 0, body.max_sources),
            retrieval=info,
            generation=generation,
        )

    try:
        ans = generator.generate(body.q, docs, max_tokens=body.max_tokens,
                                 **_audit_kwargs(body.audit_mode))
        ans.retrieval = info
    except Exception as e:
        # Return a provider-aware payload the agent can relay instead of a raw
        # 500; the selected backend may be remote, local, or request-specific.
        backend = getattr(
            generator.llm, "backend", generator.llm.provider)
        model = generator.llm.model
        return QueryOut(
            answer=(
                f"Generation backend {backend!r} "
                f"(model {model!r}) failed — "
                f"{type(e).__name__}: {e}. "
                "Tip: POST /search (or retrieve_only=true) still works without it."
            ),
            confidence="ERROR",
            citations=[],
            sources=_sources_out(
                docs, [], body.include_text or 0, body.max_sources),
            retrieval=info,
            generation={
                "backend": backend,
                "model": model,
                "error": f"{type(e).__name__}: {e}",
            },
        )

    return _answer_out(body, generator, ans, info, t0)


def _retrieve_only_out(body: QueryIn, docs: list, info: dict, t0: float,
                       endpoint: str = "/query(retrieve_only)") -> QueryOut:
    """/query's retrieve_only answer; /query/stream's done event is this same object."""
    inc = 1200 if body.include_text is None else body.include_text
    _record_history(endpoint, body, info,
                    "RETRIEVE_ONLY", len(docs), t0,
                    timings={"retrieval": info.get("timings"),
                             "generation": None})
    return QueryOut(
        answer="",
        confidence="RETRIEVE_ONLY",
        citations=[],
        sources=_sources_out(docs, [], inc, body.max_sources),
        retrieval=info,
    )


def _answer_out(body: QueryIn, generator: Generator, ans: Any, info: dict, t0: float,
                endpoint: str = "/query") -> QueryOut:
    """/query's generated answer; /query/stream's done event is this same object."""
    citations = [CitationOut(n=c.number, label=c.source_label, supported=c.supported)
                 for c in ans.citations]
    _record_history(endpoint, body, ans.retrieval, ans.confidence,
                    len(ans.sources), t0,
                    timings={"retrieval": info.get("timings"),
                             "generation": ans.timings})
    # The generation call's own stages (generate / parse / verify); retrieval's
    # are in retrieval["timings"].
    generation = _generation_out(generator, ans.usage)
    generation["timings"] = ans.timings or {}
    _put_served(generation, ans)
    _put_confidence_note(generation, ans)
    return QueryOut(
        answer=ans.text,
        confidence=ans.confidence,
        citations=citations,
        sources=_sources_out(ans.sources, ans.citations,
                             body.include_text or 0, body.max_sources),
        retrieval=ans.retrieval or {},
        generation=generation,
        verification=ans.verification,
        audit=getattr(ans, "audit", None),
    )


@app.post("/query/stream")
def query_stream(body: QueryIn) -> EventSourceResponse:
    """POST /query as Server-Sent Events (docs/api.md, "Streaming answers"): `retrieval`
    once, `delta` text as the model writes it, then `done` carrying the whole object
    POST /query returns, plus generation.streamed; or a terminal `error` in place of
    `done`. Same body, guard, profiles and audit_mode as /query."""
    rag = _rag()                    # not ready: the same 503 as /query, before the stream opens
    # A comment line every 15 s keeps proxies from closing a quiet stream (retrieval,
    # a slow first token, the audit's LLM pass).
    return _StreamResponse(_in_threadpool(_query_events(rag, body)), ping=15)


_END = object()
# Yielded by an event generator that is waiting on other threads: nothing is sent,
# but its worker thread returns, so a client's hang-up is seen within one tick.
_IDLE = object()


async def _in_threadpool(events: Iterator[Any]) -> AsyncIterator[Any]:
    """starlette's iterate_in_threadpool, except that `events` is closed however the
    iteration ends. When a client hangs up, the cancelled iteration's traceback keeps a
    plain iterate_in_threadpool frame, and with it the upstream LLM stream, alive until
    the cyclic garbage collector gets to it. Closing here stops the upstream once the
    worker's current next() returns, that is at the next upstream event: the cancel
    never abandons a worker thread, so one waiting on the provider (Claude thinking
    before its first word, the audit's LLM pass) finishes that wait first."""
    try:
        while True:
            item = await run_in_threadpool(next, events, _END)
            if item is _END:
                return
            if item is not _IDLE:
                yield item
    finally:
        events.close()


class _StreamResponse(EventSourceResponse):
    """Closes its body once the response is over: a client that hangs up while an
    event is being sent leaves the body suspended, not cancelled."""

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.body_iterator.aclose()


def _sse(event: str, data: dict) -> JSONServerSentEvent:
    return JSONServerSentEvent(data, event=event)


def _query_events(rag: RAGPipeline, body: QueryIn) -> Iterator[JSONServerSentEvent]:
    """One /query/stream call. A failure that has no step of its own still ends the
    stream with `error` (and the log), never with a stream that just stops."""
    try:
        yield from _query_steps(rag, body)
    except Exception as e:                      # noqa: BLE001 — reported to the client and logged
        log.exception("POST /query/stream failed")
        yield _sse("error", {"error": f"{type(e).__name__}: {e}", "status": 500})


def _provider_status(e: Exception) -> int | None:
    """The provider's own HTTP status for a failed generation (401 bad key, 429,
    529 ...), or None. An error the API sends inside a stream it already opened
    (`event: error`, e.g. overloaded_error) reaches the SDK as an error carrying
    that stream's HTTP 200: a success code is never reported as a failure's
    status."""
    status = getattr(e, "status_code", None)
    return status if isinstance(status, int) and status >= 400 else None


def _query_steps(rag: RAGPipeline, body: QueryIn) -> Iterator[JSONServerSentEvent]:
    """/query's steps in /query's order, shaped by /query's own helpers. Where /query
    answers confidence ERROR (or a 409), the stream ends with `error`, the same text."""
    t0 = time.perf_counter()
    try:
        body, profile = _apply_profile(body)
    except KeyError as e:
        yield _sse("error", {"error": f"Bad request: {e.args[0]}", "status": 400})
        return
    try:
        docs, info = rag.search(body.q, **_retrieval_kwargs(body))
    except (KeyError, ValueError) as e:
        yield _sse("error", {"error": f"Bad request: {e.args[0]}", "status": 400})
        return
    except RerankerExecutionError as e:
        yield _sse("error", {"error": f"Reranking failed: {e}", "status": None})
        return
    except RouteUnavailableError as e:
        yield _sse("error", {"error": str(e), "status": 409})
        return
    except Exception as e:
        yield _sse("error", {"error": f"Retrieval failed ({type(e).__name__}: {e})",
                             "status": None})
        return
    if profile:
        info["profile"] = profile

    if body.retrieve_only:
        out = _retrieve_only_out(body, docs, info, t0, "/query/stream(retrieve_only)")
        yield _sse("retrieval", out.model_dump(mode="json", include={"sources", "retrieval"}))
        out.generation["streamed"] = False
        out.warnings = _warnings(body, "/query/stream")
        yield _sse("done", out.model_dump(mode="json"))
        return
    # The sources as /query shows them, before any is marked cited.
    early = QueryOut(answer="", confidence="", citations=[], retrieval=info,
                     sources=_sources_out(docs, [], body.include_text or 0, body.max_sources))
    yield _sse("retrieval", early.model_dump(mode="json", include={"sources", "retrieval"}))

    try:
        generator = _body_generator(body)
    except Exception as e:
        yield _sse("error", {"error": f"Generation configuration failed: {e}", "status": None})
        return
    try:
        ans = yield from _delta_events(generator.generate_stream(
            body.q, docs, max_tokens=body.max_tokens, stage_marks=body.progress,
            **_audit_kwargs(body.audit_mode)))
        ans.retrieval = info
    except Exception as e:
        backend = getattr(generator.llm, "backend", generator.llm.provider)
        yield _sse("error", {
            "error": (f"Generation backend {backend!r} (model {generator.llm.model!r}) failed — "
                      f"{type(e).__name__}: {e}. "
                      "Tip: POST /search (or retrieve_only=true) still works without it."),
            "status": _provider_status(e)})
        return
    out = _answer_out(body, generator, ans, info, t0, "/query/stream")
    out.generation["streamed"] = bool(ans.streamed)
    out.warnings = _warnings(body, "/query/stream")
    yield _sse("done", out.model_dump(mode="json"))


def _delta_events(stream: Iterator[str]) -> Iterator[JSONServerSentEvent]:
    """`stream`'s text as `delta` events of display text (contract 2.1: no reasoning
    block, no CONFIDENCE line; src/generation/stream_display.py); returns the
    stream's own return value (generate_stream()'s Answer). Closing this closes
    `stream`, and so the LLM's HTTP stream under it."""
    shown = DisplayText()
    try:
        while True:
            try:
                text = next(stream)
            except StopIteration as stop:
                if rest := shown.flush():
                    yield _sse("delta", {"text": rest})
                return stop.value
            if isinstance(text, StageMark):
                if rest := shown.flush():
                    yield _sse("delta", {"text": rest})
                yield _sse("stage", {"stage": text.stage})
                continue
            if text := shown.feed(text):
                yield _sse("delta", {"text": text})
    finally:
        stream.close()


@app.post("/search")
@_warns("/search")
def search(body: SearchIn) -> dict:
    """
    Retrieval ONLY — hybrid search + rerank, no generation. The response is
    the reranked chunks with human labels and (by default) their text, so an
    agent with its own strong model can ground itself on the indexed corpus
    and reason over them directly. Zero dependency on the generation proxy.
    """
    rag = _rag()
    t0 = time.perf_counter()
    try:
        body, profile = _apply_profile(body)
        docs, info = rag.search(body.q, **_retrieval_kwargs(body))
    except (KeyError, ValueError) as e:
        return {"error": e.args[0], "results": [], "retrieval": {}}
    except RerankerExecutionError as e:
        return {"error": f"Reranking failed: {e}",
                "results": [], "retrieval": {}}
    except RouteUnavailableError as e:
        raise HTTPException(status_code=409, detail={"error": str(e)}) from e
    except Exception as e:
        return {"error": f"Retrieval failed ({type(e).__name__}: {e})",
                "results": [], "retrieval": {}}
    if profile:
        info["profile"] = profile
    _record_history("/search", body, info, "RETRIEVE_ONLY", len(docs), t0,
                    timings=info.get("timings"))
    results = _sources_out(docs, [], body.include_text, body.max_sources)
    return {
        "results": [r.model_dump() for r in results],
        "retrieval": info,
    }


def _graph() -> Any:
    """The graph expander, or a 503 that says why there isn't one."""
    graph = getattr(_rag(), "graph", None)
    if graph is None:
        raise HTTPException(
            status_code=503,
            detail="graph mode is not available on this pipeline build")
    if not graph.enabled:
        raise HTTPException(
            status_code=503,
            detail="graph mode is EXPERIMENTAL and switched off — turn it on "
                   "in the management console under Settings > Experimental "
                   "features, or set graph.enabled: true in config.yaml, then "
                   "restart this API. /query and /search are unaffected")
    return graph


@app.post("/graph/expand")
@_warns("/graph/expand")
def graph_expand(body: GraphExpandIn) -> dict:
    """
    Walk the canvas graph. NO LLM is involved, so this works with the
    generation proxy down — human-in-the-loop option (c), raw graph retrieval.

    Seed EITHER from a query (a search restricted to graph.file_type) OR from
    explicit chunk ids taken from a previous result. The response carries the
    nodes, the tree that was walked (parent -> child with each edge's label
    and direction), the edges that loop back onto already-reached nodes, and
    which cap — if any — stopped the walk.
    """
    graph = _graph()
    t0 = time.perf_counter()
    has_q = bool(body.q and body.q.strip())
    has_seeds = bool(body.seeds)
    if has_q == has_seeds:
        raise HTTPException(
            status_code=400,
            detail="supply exactly one of `q` (search for seeds) or `seeds` "
                   "(chunk ids from a previous result) — "
                   + ("both were given" if has_q else "neither was given"))

    missing: list[str] = []
    # 'km:<map>#<node>' ids seed the staged-map walk; every other id is a chunk's.
    map_ids = [] if has_q else [str(s) for s in body.seeds if str(s).startswith(KM_PREFIX)]
    try:
        if has_q:
            seeds = graph.seed_from_query(
                body.q.strip(), seed_top_k=body.seed_top_k, rerank=body.rerank)
        else:
            chunk_ids = [str(s) for s in body.seeds if not str(s).startswith(KM_PREFIX)]
            seeds, missing = graph.seed_from_ids(chunk_ids) if chunk_ids else ([], [])
            if missing:
                # A seed the index does not hold is a caller error worth
                # naming, not a silently smaller traversal.
                raise HTTPException(
                    status_code=400,
                    detail={"error": "unknown seed chunk id(s)",
                            "unknown": missing})
    except HTTPException:
        raise
    except RerankerExecutionError as e:
        return {"error": f"Reranking failed: {e}", "nodes": [], "tree": []}
    except Exception as e:
        return {"error": f"Seeding failed ({type(e).__name__}: {e})",
                "nodes": [], "tree": []}

    walk = {"depth": body.depth, "max_per_hop": body.max_per_hop, "max_total": body.max_total}
    try:
        # The active vault's staged knowledge maps, walked beside the canvas lane
        # (None: graph.knowledge_maps is off or no map is staged).
        map_walk = graph.walk_maps(
            body.q.strip() if has_q else None, seed_ids=map_ids or None,
            seed_top_k=body.seed_top_k, direction=body.direction,
            edge_types=body.edge_types, **walk)
    except UnknownMapNodeError as e:     # an unknown map node id: a caller error, named
        # Only this one is the caller's fault. Any other ValueError from the walk
        # (numpy, the embedder, Chroma, a page that will not convert) is the server's,
        # so it falls through to the failed-walk answer below, never a 400.
        raise HTTPException(status_code=400, detail={"error": str(e)}) from e
    except Exception as e:
        return {"error": f"Knowledge-map walk failed ({type(e).__name__}: {e})",
                "nodes": [], "tree": []}

    if not seeds and not (map_walk and map_walk["stats"]["map_seeds"]):
        note = (f"no {graph.file_type} chunks matched"
                + ("" if map_walk else " and no knowledge map is staged for this vault")
                + f" — this mode traverses the {graph.file_type} lane and the "
                  "vault's staged knowledge maps")
        # The map walk's own note (maps skipped as unreadable, a PDF not indexed)
        # travels too: this early answer is the only one such a vault gets.
        if map_walk and map_walk.get("note"):
            note = f"{note}. {map_walk['note']}"
        return {"nodes": [], "tree": [], "cross_edges": [],
                "stats": {"seeds": 0, "nodes": 0, "edges": 0,
                          "truncated_at": None},
                "note": note}

    try:
        result = graph.expand(seeds, **walk,
                              bridges=body.bridges, cross_canvas=body.cross_canvas,
                              wikilinks=body.wikilinks, direction=body.direction,
                              edge_types=body.edge_types)
        if map_walk:
            result = graph.merge_walks(result, map_walk)
        # The map view only (graph_search walks never pay for it): each generated
        # node's routed_ids, which the console sends /answer in its place.
        graph.attach_routed_ids(result["nodes"])
    except Exception as e:
        return {"error": f"Traversal failed ({type(e).__name__}: {e})",
                "nodes": [], "tree": []}

    cap = body.include_text
    for node in result["nodes"]:
        text = (node.get("text") or "").strip()
        node["text"] = (text if len(text) <= cap
                        else text[: cap - 1].rstrip() + "…") if cap else None
    result["q"] = body.q
    result["seed_ids"] = [d.id for d in seeds] + [
        n["id"] for n in result["nodes"] if n.get("kind") == "map" and n["depth"] == 0]
    result["seeded_by"] = "query" if has_q else "ids"
    result["file_type"] = graph.file_type
    result["ms"] = int((time.perf_counter() - t0) * 1000)
    if not result["stats"]["edges_labelled"]:
        # Appended, like the bridges note below: merge_walks may already have put the
        # map walk's note here, and assigning would erase it.
        msg = ("some chunks predate the aligned canvas_edges metadata, so their "
               "edges came back UNLABELLED (direction '--'). Re-run "
               "`main.py ingest-canvas` and append to restore labels.")
        result["note"] = f"{result['note']} {msg}" if result.get("note") else msg
    unbridged = result["stats"].get("bridges_unavailable")
    if unbridged:
        msg = (f"{unbridged} canvas chunk(s) predate canvas_edge_files, so their file nodes "
               "were not bridged: run canvas_refresh.py, then rebuild_bm25.py, then restart "
               "this API")
        result["note"] = f"{result['note']} {msg}" if result.get("note") else msg
    return result


@app.post("/answer", response_model=QueryOut)
@_warns("/answer")
def answer(body: AnswerIn) -> QueryOut:
    """
    Grounded generation over a document set the CALLER chose — the other half
    of graph mode's human-in-the-loop fork. `docs` is a list of chunk ids;
    merging a previous result with a traversal is simply both id lists.

    Retrieval does not run. Which chunks ground the answer is entirely the
    caller's decision, which is the point.
    """
    rag = _rag()
    t0 = time.perf_counter()
    try:
        body, profile = _apply_profile(body)
    except KeyError as e:                       # a 400, as every caller error here is
        raise HTTPException(status_code=400, detail=e.args[0]) from e
    ids = [str(d) for d in dict.fromkeys(body.docs)]
    unfetchable = [i for i in ids if i.startswith(("live:", "parent:"))]
    if unfetchable:
        raise HTTPException(
            status_code=400,
            detail={"error": "these evidence ids cannot ground an answer: "
                             "live excerpts are not indexed records, and "
                             "parent sections are served by GET /chunks",
                    "ids": unfetchable})
    try:
        rows = rag.retriever._get_collection().get(
            ids=ids, include=["documents", "metadatas"])
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Chunk store unavailable ({type(e).__name__}: {e})") from e
    by_id = {str(i): (t, m) for i, t, m in
             zip(rows.get("ids") or [], rows.get("documents") or [],
                 rows.get("metadatas") or [])}
    missing = [i for i in ids if i not in by_id]
    if missing:
        # Never a silently smaller context: an answer grounded on fewer
        # documents than the caller chose is a different answer.
        raise HTTPException(
            status_code=400,
            detail={"error": "unknown chunk id(s) — no answer was generated",
                    "unknown": missing})
    docs = [RetrievedDoc(id=i, text=by_id[i][0] or "", metadata=by_id[i][1] or {})
            for i in ids]
    for d in docs:
        d.debug["provenance"] = provenance_of(d.metadata, rag.provenance_map)
    if rag.generated_mode != "off":
        # Spec §5.5: these ids skip retrieval, so the mode is applied here. Refused,
        # never dropped: an answer over fewer documents is a different answer.
        generated = [d.id for d in docs if d.debug["provenance"] == "generated"]
        if generated:
            detail = {"error": "generated chunks are maps, not evidence: answer "
                               "from the primary pages they cite",
                      "ids": generated}
            rp = rag.retriever.route_pointers
            if rp is not None:      # each id's targets the store can serve; none: the id is left out
                detail["routes_to"] = {
                    g: t for g in generated
                    if (t := [x for x in rp.targets(g) or [] if rag.retriever.servable(x)])}
            raise HTTPException(status_code=400, detail=detail)
    # Built BEFORE generation so a generation failure still reports what
    # grounded the attempt — an error payload with an empty echo reads as if
    # nothing was chosen, when in fact the caller chose everything.
    info = {"mode": "caller_supplied_docs", "docs": len(docs),
            "retrieval_ran": False}
    if profile:
        info["profile"] = profile

    try:
        generator = _body_generator(body)
    except Exception as e:
        return QueryOut(
            answer=f"Generation configuration failed: {e}",
            confidence="ERROR", citations=[],
            sources=_sources_out(docs, [], body.include_text or 0,
                                 body.max_sources),
            retrieval=info,
            generation={"backend": body.provider, "model": body.model,
                        "error": str(e)})
    try:
        ans = generator.generate(body.q, docs, max_tokens=body.max_tokens,
                                 **_audit_kwargs(body.audit_mode))
    except Exception as e:
        backend = getattr(generator.llm, "backend", generator.llm.provider)
        return QueryOut(
            answer=(f"Generation backend {backend!r} (model "
                    f"{generator.llm.model!r}) failed — {type(e).__name__}: {e}. "
                    "Tip: POST /graph/expand still returns the documents "
                    "without any LLM."),
            confidence="ERROR", citations=[],
            sources=_sources_out(docs, [], body.include_text or 0,
                                 body.max_sources),
            retrieval=info,
            generation={"backend": backend, "model": generator.llm.model,
                        "error": f"{type(e).__name__}: {e}"})

    ans.retrieval = info
    _record_history("/answer", body, info, ans.confidence, len(ans.sources), t0)
    generation = _generation_out(generator, ans.usage)
    _put_served(generation, ans)
    _put_confidence_note(generation, ans)
    return QueryOut(
        answer=ans.text,
        confidence=ans.confidence,
        citations=[CitationOut(n=c.number, label=c.source_label, supported=c.supported)
                   for c in ans.citations],
        sources=_sources_out(ans.sources, ans.citations,
                             body.include_text or 0, body.max_sources),
        retrieval=info,
        generation=generation,
        verification=ans.verification,
        audit=getattr(ans, "audit", None),
    )


@app.post("/evidence_pack")
@_warns("/evidence_pack")
def evidence_pack(body: EvidencePackIn) -> dict:
    """
    One call for a multi-part question: a search (plus, with graph=true, a graph
    walk) per sub-question, merged into one evidence list with provenance,
    coverage and gaps. NO LLM: the calling agent does the reasoning. Indexed
    evidence only, so every id is checkable with GET /chunks/{id}.
    """
    rag = _rag()
    t0 = time.perf_counter()
    if body.max_sources is not None:
        raise HTTPException(
            status_code=400,
            detail="max_sources does not apply to an evidence pack: top_k is per "
                   "sub-question, so send top_k instead")
    if body.graph:
        _graph()            # the 503 naming graph.enabled, never a graph-less pack
    try:
        body, profile = _apply_profile(body)    # once: every sub-question's search takes it
    except KeyError as e:                       # the 400 an unknown preset gets below
        raise HTTPException(status_code=400, detail=e.args[0]) from e
    cfg = _STATE["cfg"]
    kw = _retrieval_kwargs(body)
    kw["top_k"] = body.top_k or cfg.get("evidence_pack.top_k", 5)
    walk = {k: getattr(body, k) for k in _WALK_FIELDS} if body.graph else None
    try:
        pack = build_evidence_pack(
            rag, question=body.q, sub_questions=body.sub_questions, search_kwargs=kw,
            graph=walk, top_k=kw["top_k"],
            min_score=(body.min_score if body.min_score is not None
                       else cfg.get("evidence_pack.min_score")),
            include_text=(body.include_text if body.include_text is not None
                          else cfg.get("evidence_pack.include_text", 600)),
            max_sub_questions=int(cfg.get("evidence_pack.max_sub_questions", 4)))
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=400, detail=e.args[0]) from e
    except RerankerExecutionError as e:
        return {"error": f"Reranking failed: {e}", "evidence": [], "retrieval": []}
    except RouteUnavailableError as e:
        raise HTTPException(status_code=409, detail={"error": str(e)}) from e
    except Exception as e:
        return {"error": f"Evidence pack failed ({type(e).__name__}: {e})",
                "evidence": [], "retrieval": []}
    if profile:
        for entry in pack["retrieval"]:         # one entry per sub-question's search
            entry["profile"] = profile
    pack["ms"] = int((time.perf_counter() - t0) * 1000)
    return pack


@app.get("/providers")
def providers() -> dict:
    """Configured generation backends and readiness, never secret values."""
    gen = _rag().generator
    efforts = getattr(gen.llm, "efforts", None)
    return {
        "active": {**_generation_out(gen), "effort": getattr(gen.llm, "effort", None),
                   "efforts": efforts() if callable(efforts) else []},
        "providers": _provider_catalog(),
        "note": "available means the configured key is present and, when a "
                "provider declares a key type, its prefix is compatible. "
                "Endpoint reachability is checked only when a query runs.",
    }


@app.get("/chunks/{chunk_id}")
def chunk(chunk_id: str, include_text: int = 6000) -> dict:
    """Fetch one stable evidence id returned by /search or /compare."""
    cap = max(0, min(int(include_text), 20000))
    if chunk_id.startswith("live:"):
        raise HTTPException(
            status_code=404,
            detail="Live Omnisearch evidence is not stored in the index; "
                   "its source reports lookup_available=false.",
        )
    if chunk_id.startswith("parent:"):
        parent_id = chunk_id.removeprefix("parent:")
        parent_ctx = getattr(_rag(), "parent_ctx", None)
        if not parent_id or parent_ctx is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown evidence id {chunk_id!r}")
        record = parent_ctx._load().get(parent_id)
        if record is None:
            raise HTTPException(
                status_code=404, detail=f"Unknown evidence id {chunk_id!r}")
        text = str(record.get("text") or "").strip()
        if cap and len(text) > cap:
            text = text[: cap - 1].rstrip() + "..."
        elif not cap:
            text = None
        return {
            "id": chunk_id,
            "kind": "parent_section",
            "text": text,
            "metadata": {
                key: value for key, value in record.items()
                if key not in {"text", "parent_id"}
            },
        }
    try:
        row = _rag().retriever._get_collection().get(
            ids=[chunk_id], include=["documents", "metadatas"])
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Chunk store unavailable ({type(e).__name__}: {e})") from e
    ids = row.get("ids") or []
    if not ids:
        raise HTTPException(status_code=404, detail=f"Unknown chunk id {chunk_id!r}")
    text = ((row.get("documents") or [""])[0] or "").strip()
    if cap and len(text) > cap:
        text = text[: cap - 1].rstrip() + "..."
    elif not cap:
        text = None
    return {
        "id": str(ids[0]),
        "kind": "chunk",
        "text": text,
        "metadata": (row.get("metadatas") or [{}])[0] or {},
    }


@app.post("/compare")
def compare(body: CompareIn) -> dict:
    """Run one query as a bounded tree of retrieval/provider branches.

    Retrieval runs branch by branch, in request order, to protect the shared
    cross-encoder. Branches that differ only by provider/model reuse one exact
    evidence set, making the answer comparison about the LLM rather than
    retrieval noise. In query mode the generation calls then run concurrently,
    one worker per branch, and each row reports its own `generation.ms`.
    """
    _check_compare(body)
    rag = _rag()
    t0 = time.perf_counter()
    out: list[dict[str, Any]] = []
    jobs: list[tuple[dict[str, Any], Any, list]] = []
    for row, job in _compare_branches(rag, body):
        out.append(row)
        if job is not None:
            jobs.append((row, *job))
    _generate_rows(body, jobs)
    return _compare_out(body, out, t0)


def _check_compare(body: CompareIn) -> None:
    """The /compare request checks that come before any work: a 400 each."""
    branch_ids = [branch.id for branch in body.branches]
    if len(set(branch_ids)) != len(branch_ids):
        raise HTTPException(status_code=400, detail="compare branch ids must be unique")
    if body.mode == "query" and len(body.branches) > _BRANCH_MAX_QUERY:
        raise HTTPException(
            status_code=400,
            detail=f"query comparisons are capped at {_BRANCH_MAX_QUERY} "
                   f"generated branches; use mode='search' for wider evidence "
                   f"fan-out")


def _compare_branches(rag: Any, body: CompareIn
                      ) -> Iterator[tuple[dict[str, Any], tuple[Any, list] | None]]:
    """/compare's first phase, branch by branch in request order: each row with
    its evidence (retrieval runs here, one branch at a time, for the shared
    cross-encoder) and, for a query-mode branch, the generator that answers it.
    Yields (row, job): job is (generator, docs), or None when the branch has no
    generation to run (search mode, or a retrieval or configuration error, which
    the row already reports). A route the server cannot serve is a 409 for the
    whole request."""
    evidence: dict[str, tuple[list, dict]] = {}
    for branch in body.branches:
        request = branch.model_dump(exclude_none=True)
        row: dict[str, Any] = {
            "id": branch.id,
            "label": branch.label or branch.id,
            "request": request,
            "answer": "",
            "confidence": "RETRIEVE_ONLY",
            "citations": [],
            "sources": [],
            "retrieval": {},
            "generation": {},
            "verification": None,
            "audit": None,
            "error": None,
            "retrieval_error": False,
        }
        try:
            branch, profile = _apply_profile(branch)
            cache_key = _retrieval_cache_key(branch)     # the resolved knobs, never the name
            if cache_key not in evidence:
                evidence[cache_key] = rag.search(
                    body.q, **_retrieval_kwargs(branch))
            docs, info = evidence[cache_key]
            # A copy: branches that share evidence share its info dict.
            row["retrieval"] = {**info, "profile": profile} if profile else info
            row["sources"] = [
                source.model_dump()
                for source in _sources_out(
                    docs, [], body.include_text, body.max_sources)
            ]
        except (KeyError, ValueError) as e:
            row["error"] = f"Bad branch configuration: {e.args[0]}"
            row["retrieval_error"] = True
            yield row, None
            continue
        except RerankerExecutionError as e:
            row["error"] = f"Reranking failed: {e}"
            row["retrieval_error"] = True
            yield row, None
            continue
        except RouteUnavailableError as e:
            # Not a branch result: this server cannot route, so the whole request is a 409.
            raise HTTPException(status_code=409, detail={"error": str(e)}) from e
        except Exception as e:
            row["error"] = f"Retrieval failed ({type(e).__name__}: {e})"
            row["retrieval_error"] = True
            yield row, None
            continue

        if body.mode != "query":
            yield row, None
            continue
        try:
            generator = _generator_for(branch.provider, branch.model)
        except Exception as e:
            backend = (
                branch.provider
                or getattr(
                    rag.generator.llm,
                    "backend",
                    rag.generator.llm.provider,
                )
            )
            row["confidence"] = "ERROR"
            row["generation"] = {
                "backend": backend,
                "model": branch.model,
                "stage": "configuration",
                "error": f"{type(e).__name__}: {e}",
            }
            row["error"] = (
                f"Generation configuration failed "
                f"({type(e).__name__}: {e})")
            yield row, None
            continue
        row["generation"] = _generation_out(generator)
        yield row, (generator, docs)


def _generate_rows(body: CompareIn, jobs: list[tuple[dict[str, Any], Any, list]]) -> None:
    """/compare's second phase: each (row, generator, docs) job's answer, written
    into its row, all at once: one worker per branch (at most branch_limits.query).
    Branches that share a generator run at the same time too: Generator and
    LLMClient keep no per-call state, and the shared docs are only read. Each
    worker writes only its own row, and the rows stay in request order whichever
    answer comes back first."""
    if len(jobs) < 2:
        for job in jobs:
            _generate_row(body, *job)
        return
    with ThreadPoolExecutor(max_workers=len(jobs),
                            thread_name_prefix="compare-generate") as pool:
        for future in [pool.submit(_generate_row, body, *job) for job in jobs]:
            future.result()


def _generate_row(body: CompareIn, row: dict[str, Any], generator: Any, docs: list,
                  on_delta: Any = None) -> None:
    """One query-mode branch's answer, written into its row. A failure stays on
    the row. `generation.ms` is the call's own wall-clock time. With `on_delta`
    (/compare/stream) the answer streams, each piece of text handed to it, and
    the row is the one generate() would have built from the same text."""
    t = time.perf_counter()
    try:
        if on_delta is None:
            answer = generator.generate(
                body.q, docs, max_tokens=body.max_tokens,
                **_audit_kwargs(body.audit_mode))
        else:
            answer = _drain(generator.generate_stream(
                body.q, docs, max_tokens=body.max_tokens,
                **_audit_kwargs(body.audit_mode)), on_delta)
        row["answer"] = answer.text
        row["confidence"] = answer.confidence
        row["citations"] = [
            {"n": citation.number, "label": citation.source_label,
             "supported": citation.supported}
            for citation in answer.citations
        ]
        row["verification"] = answer.verification
        row["audit"] = getattr(answer, "audit", None)
        row["sources"] = [
            source.model_dump()
            for source in _sources_out(
                docs, answer.citations, body.include_text,
                body.max_sources)
        ]
        row["generation"] = _generation_out(generator, answer.usage)
        _put_served(row["generation"], answer)
        _put_confidence_note(row["generation"], answer)
    except Exception as e:
        row["confidence"] = "ERROR"
        row["generation"] = {
            **_generation_out(generator),
            "stage": "request",
            "error": f"{type(e).__name__}: {e}",
        }
        row["error"] = (
            f"Generation failed ({type(e).__name__}: {e})")
    row["generation"]["ms"] = int((time.perf_counter() - t) * 1000)


def _drain(stream: Iterator[str], on_delta: Any) -> Any:
    """Hand a generate_stream generator's text to on_delta; return its Answer. The
    stream is closed however this ends, which closes the LLM stream under it: from
    this thread, the one inside it."""
    try:
        while True:
            on_delta(next(stream))
    except StopIteration as stop:
        return stop.value
    finally:
        stream.close()


class _HungUp(BaseException):
    """The /compare/stream client hung up: a branch stops at its next delta. Not an
    Exception, so _generate_row does not record it as the branch's failure."""


@app.post("/compare/stream")
def compare_stream(body: CompareIn) -> EventSourceResponse:
    """POST /compare as Server-Sent Events (docs/api.md, "Streaming comparison
    trees"): `branch_retrieval` per branch as its retrieval finishes, then each
    query-mode branch's `branch_delta` text as its model writes it and its
    `branch_done` row, then `done`, the complete /compare response. A failure of
    the whole request ends the stream with `error` in place of `done`."""
    _check_compare(body)            # the same 400s as /compare, before the stream opens
    rag = _rag()                    # not ready: the same 503, before the stream opens
    return _StreamResponse(_in_threadpool(_compare_events(rag, body)), ping=15)


def _compare_events(rag: Any, body: CompareIn) -> Iterator[Any]:
    """One /compare/stream call: /compare's phases, as events."""
    t0 = time.perf_counter()
    try:
        out: list[dict[str, Any]] = []
        jobs: list[tuple[dict[str, Any], Any, list]] = []
        for row, job in _compare_branches(rag, body):
            out.append(row)
            yield _sse("branch_retrieval", jsonable_encoder(
                {"branch": row["id"], "sources": row["sources"], "retrieval": row["retrieval"]}))
            if job is None:
                yield _sse("branch_done", jsonable_encoder({"branch": row["id"], "row": row}))
            else:
                jobs.append((row, *job))
        yield from _streamed_rows(body, jobs)
        yield _sse("done", jsonable_encoder(_compare_out(body, out, t0, "/compare/stream")))
    except HTTPException as e:                  # the route 409, as on /compare
        detail = e.detail.get("error", e.detail) if isinstance(e.detail, dict) else e.detail
        yield _sse("error", {"error": str(detail), "status": e.status_code})
    except Exception as e:                      # noqa: BLE001 — reported to the client and logged
        log.exception("POST /compare/stream failed")
        yield _sse("error", {"error": f"{type(e).__name__}: {e}", "status": 500})


def _streamed_rows(body: CompareIn, jobs: list[tuple[dict[str, Any], Any, list]]
                   ) -> Iterator[Any]:
    """_generate_rows, streaming: one worker per branch puts its text and then its
    finished row on a queue, which this turns into branch_delta and branch_done
    events as they arrive. When the client hangs up, every worker stops at its
    next delta and closes its own LLM stream. A call that yields no delta (the
    audit's verify pass, a `stream: false` backend's one call) runs to its end first."""
    if not jobs:
        return
    events: queue.Queue = queue.Queue()
    stop = threading.Event()

    def run(row: dict[str, Any], generator: Any, docs: list) -> None:
        shown = DisplayText()                   # display text, as on /query/stream

        def delta(text: str) -> None:
            if stop.is_set():
                raise _HungUp
            if text := shown.feed(text):
                events.put(("branch_delta", {"branch": row["id"], "text": text}))
        try:
            _generate_row(body, row, generator, docs, on_delta=delta)
            if rest := shown.flush():
                events.put(("branch_delta", {"branch": row["id"], "text": rest}))
            events.put(("branch_done", {"branch": row["id"], "row": row}))
        finally:
            events.put(None)                    # this worker is finished

    pool = ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="compare-stream")
    try:
        for job in jobs:
            pool.submit(run, *job)
        running = len(jobs)
        while running:
            try:
                item = events.get(timeout=0.5)
            except queue.Empty:
                yield _IDLE
                continue
            if item is None:
                running -= 1
                continue
            name, data = item
            yield _sse(name, jsonable_encoder(data))
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)


def _compare_out(body: CompareIn, out: list[dict[str, Any]], t0: float,
                 endpoint: str = "/compare") -> dict[str, Any]:
    """The /compare response for finished rows, recorded in the history."""
    summary = _comparison_summary(out)
    _record_history(
        endpoint, body,
        {"mode": body.mode,
         "branches": [b["id"] for b in out],
         "successful_branches": summary["successful_branches"]},
        "RETRIEVE_ONLY" if body.mode == "search" else "COMPARE",
        len(summary["membership"]), t0,
    )
    warnings = _warnings(body, endpoint)
    return {
        "q": body.q,
        "mode": body.mode,
        "branches": out,
        "comparison": summary,
        "ms": int((time.perf_counter() - t0) * 1000),
        **({"warnings": warnings} if warnings else {}),
    }


@app.get("/compare/options")
def compare_options() -> dict:
    """Ready-to-post branch sets for POST /compare.

    /compare is the most powerful endpoint here and was also the most awkward
    to call: building a valid branch list meant reading `presets` out of
    /schema, `rerank_modes` out of /schema, and the available backends out of
    /providers, then joining the three by hand and re-deriving the branch caps
    from prose. Every caller was reimplementing the console's sidebar.

    This returns the joined result: for each comparison DIMENSION, a list of
    branches that can be posted to /compare as-is. Unavailable options are
    included but marked, so a caller can explain why a backend is missing
    instead of silently dropping it.
    """
    rag = _rag()
    cfg = _STATE.get("cfg")
    caps = {"search": _BRANCH_MAX, "query": _BRANCH_MAX_QUERY,
            "min": _BRANCH_MIN}

    presets = [
        {"id": name, "label": f"preset:{name}", "preset": name}
        for name in sorted(rag.presets or {})
    ]
    # The config-only baseline is the branch people forget to include, and
    # without it a comparison has nothing to be measured against.
    presets.insert(0, {"id": "baseline", "label": "Config baseline",
                       "auto_preset": False})

    rerankers = [{"id": f"rerank_{m}", "label": f"rerank:{m}", "rerank": m}
                 for m in RERANK_MODES]

    providers = []
    for spec in _provider_catalog():
        providers.append({
            "id": f"provider_{spec['name']}",
            "label": spec.get("label") or spec["name"],
            "provider": spec["name"],
            "available": spec["available"],
            "unavailable_reason": _unavailable_reason(spec),
        })
    models, model_problems = _model_branches(cfg)

    return {
        "branch_limits": caps,
        "modes": {
            "search": "evidence only; no generation backend needed",
            "query": f"generated answers; capped at {_BRANCH_MAX_QUERY} branches",
        },
        "dimensions": {
            "preset": {
                "mode": "search",
                "purpose": "same retrieval knobs, different named bundles",
                "branches": presets,
            },
            "profile": {
                "mode": "search",
                "purpose": "same question, different depth: each branch takes its "
                           "profile's retrieval keys (the tree's audit_mode governs "
                           "generation)",
                "branches": [{"id": f"profile_{name}", "label": f"profile:{name}",
                              "profile": name} for name in _STATE.get("profiles", {})],
            },
            "reranker": {
                "mode": "search",
                "purpose": "same candidate pool, different final ordering",
                "branches": rerankers,
            },
            "provider": {
                "mode": "query",
                "purpose": "identical evidence, different generation backend — "
                           "so differences are about the answer, not retrieval",
                "branches": providers,
            },
            "model": {
                "mode": "query",
                "purpose": "identical evidence, different model: one branch per "
                           "entry in each provider's `models:` list",
                "branches": models,
                "problems": model_problems,
            },
        },
        "usage": "pick one dimension, take 2+ of its branches, and POST them as "
                 "`branches` to /compare with your question and that "
                 "dimension's `mode`.",
    }


# What CompareBranchIn.id refuses; a model id's other characters become "-", so a
# listed model always yields a branch that can be posted as it is.
_BRANCH_ID_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")


def _unavailable_reason(spec: dict[str, Any]) -> str | None:
    """Why a catalog backend cannot answer, as /compare/options says it; None
    when it can."""
    if spec["available"]:
        return None
    return (f"{spec['api_key_env']} is not set or is the wrong credential type"
            if spec.get("api_key_env") else "not configured")


def _model_branches(cfg: Config) -> tuple[list[dict[str, Any]], list[str]]:
    """The /compare/options `model` dimension (contract 2.5): one query-mode
    branch per entry in each registry provider's `models:` list (contract 2.2),
    marked available or not the way the `provider` dimension marks its backend,
    plus the problems found in those lists."""
    registry = cfg.get("providers", {}) or {}
    branches: list[dict[str, Any]] = []
    problems: list[str] = []
    taken: set[str] = set()
    for spec in _provider_catalog():
        name = spec["name"]
        listed, found = _registry_models(name, (registry.get(name) or {}).get("models"))
        problems += found
        for model in listed:
            bid = _BRANCH_ID_UNSAFE.sub("-", f"model_{name}_{model['id']}")[:64]
            if bid in taken:
                problems.append(f"providers.{name}.models: {model['id']} gives the branch "
                                f"id {bid}, which another model already has; left out")
                continue
            taken.add(bid)
            branches.append({
                "id": bid,
                # CompareBranchIn.label holds at most 100 characters.
                "label": (model["label"] or model["id"])[:100],
                "note": model["note"],
                "provider": name,
                "model": model["id"],
                "available": spec["available"],
                "unavailable_reason": _unavailable_reason(spec),
                "efforts": efforts_for(spec["kind"], model["id"],
                                       (registry.get(name) or {}).get("reasoning_efforts")),
            })
    return branches, problems


@app.get("/history")
def history(limit: int = 20) -> dict:
    """
    The last calls to /search, /query and /compare (newest first, in-memory,
    resets on restart): question, the knobs the caller sent, the retrieval echo
    of what actually ran, confidence and timing. An agent tuning
    hyperparameters reads this instead of re-deriving what it already tried.
    """
    return {"calls": list(_HISTORY)[: max(1, min(limit, 50))],
            "note": "in-memory since the last :8051 restart; knobs shows only "
                    "what the caller explicitly set, plus, on /search, /query and "
                    "/answer, what a named profile filled (retrieval.profile.applied); "
                    "a /compare entry keeps its branches as sent (each /compare "
                    "response row's retrieval.profile.applied says what its profile "
                    "filled) — everything else ran on preset/config defaults (see "
                    "retrieval for the effective values)."}


@app.get("/omnisearch")
def omnisearch(q: str, k: int = 8) -> dict:
    """
    Raw LIVE-vault lookup via Obsidian's Omnisearch plugin (no index, no LLM).
    Useful for "did I write anything about X recently" — including notes not
    yet ingested. Requires Obsidian open with Omnisearch's HTTP server on.
    """
    omni = _rag().retriever.omnisearch
    if omni is None:
        return {"error": "Omnisearch is not configured — add the "
                         "retrieval.omnisearch block to config.yaml.",
                "results": []}
    rows = omni.search(q, top_k=max(1, min(k, 50)))
    return {
        "results": [
            {
                "path": r.get("path"),
                "basename": r.get("basename"),
                "score": r.get("score"),
                "excerpt": r.get("excerpt"),
            }
            for r in rows
        ],
        "reachable": bool(rows) or not omni._warned_down,
    }


def _latency() -> dict:
    """p50/p95 per endpoint and per stage over the calls in _HISTORY, so an
    agent can price a call before making it. Stages nested under /query's
    retrieval/generation blocks are flattened as "retrieval.rerank"."""
    def pct(xs: list[float], q: float) -> float:
        xs = sorted(xs)                                     # nearest rank
        return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]

    def flat(t: dict, prefix: str = "") -> Iterator[tuple[str, float]]:
        for k, v in (t or {}).items():
            if isinstance(v, dict):
                yield from flat(v, f"{prefix}{k}.")
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                yield prefix + k, v

    totals: dict[str, list] = {}
    stages: dict[str, dict[str, list]] = {}
    for row in _HISTORY:
        ep = row["endpoint"]
        totals.setdefault(ep, []).append(row["ms"])
        for stage, ms in flat(row.get("timings") or {}):
            stages.setdefault(ep, {}).setdefault(stage, []).append(ms)
    return {
        "by_endpoint": {
            ep: {"calls": len(ms),
                 "total_ms": {"p50": pct(ms, .5), "p95": pct(ms, .95)},
                 "stages_ms": {s: {"p50": pct(v, .5), "p95": pct(v, .95)}
                               for s, v in stages.get(ep, {}).items()}}
            for ep, ms in totals.items()},
        "note": f"over the last {len(_HISTORY)} call(s) held in memory since the "
                "last :8051 restart (at most 50); a p95 over a handful of calls "
                "is a rough guide. Stages are in ms.",
    }


@app.get("/stats")
def stats() -> dict:
    """
    Corpus overview computed from the warm BM25 payload's metadata (already in
    memory once the first query has run). Cached after first build. Gives an
    agent/UI the domain map without a 168K-row ChromaDB scan. `latency` is
    recomputed per call from the recent-call history and never cached.
    """
    if "stats" in _STATE:
        return {**_STATE["stats"], "config": _current_config(), "latency": _latency()}
    rag = _rag()
    try:
        payload = rag.retriever._get_bm25()
        metas = payload.get("metadatas", [])
    except Exception as e:
        return {"error": f"BM25 payload unavailable ({type(e).__name__}: {e})",
                "latency": _latency()}

    by_domain: Counter = Counter()
    by_type: Counter = Counter()
    by_course: Counter = Counter()
    for m in metas:
        m = m or {}
        by_domain[str(m.get("domain") or "unknown")] += 1
        by_type[str(m.get("file_type") or "?")] += 1
        c = str(m.get("course_name") or m.get("course") or "unknown")
        by_course[c] += 1

    out = {
        "chunks": len(metas),
        "by_domain": dict(by_domain.most_common()),
        "by_file_type": dict(by_type.most_common()),
        "top_courses": dict(by_course.most_common(20)),
    }
    _STATE["stats"] = out
    return {**out, "config": _current_config(), "latency": _latency()}


# GET /outline's page size and its clamp, as GET /api/documents pages. Declared once so
# /schema publishes the numbers the route applies.
_OUTLINE_LIMIT, _OUTLINE_MAX = 50, 500


@app.get("/outline")
def outline(limit: int = _OUTLINE_LIMIT, offset: int = 0, domain: str = "", course: str = "") -> dict:
    """What the vault holds, for an agent that does not know it (route-then-cite §5.7):
    the primary sources by domain and course, paged over sources, and the generated
    maps whole and apart. Built when this API started (RAGPipeline.outline)."""
    out = _rag().outline
    limit, offset = max(1, min(limit, _OUTLINE_MAX)), max(0, offset)
    rows = [(g["domain"], g["course"], s) for g in out["groups"] for s in g["sources"]
            if (not domain or g["domain"] == domain)
            and (not course or course.lower() in g["course"].lower())]
    groups: list[dict] = []
    for dom, crs, s in rows[offset:offset + limit]:     # the page's groups, rebuilt
        if not groups or (groups[-1]["domain"], groups[-1]["course"]) != (dom, crs):
            groups.append({"domain": dom, "course": crs, "sources": []})
        groups[-1]["sources"].append(s)
    return {"total": len(rows), "groups": groups, "maps": out["maps"]}


@app.get("/outline/{source:path}")
def outline_source(source: str) -> dict:
    """One file's outline: a source's chapters with page ranges, or a map's concepts with
    the primary pages each cites. 404 for a file the index does not hold and for an
    agent-instruction file; 503, as /chunks answers for its store, while no bm25 index
    is built."""
    rag = _rag()
    try:
        payload = rag.retriever._get_bm25()
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"BM25 payload unavailable ({type(e).__name__}: {e}): nothing is indexed "
                   "yet, so no file has an outline. Index the vault, then restart :8051") from e
    try:
        return source_outline(payload, source, rag.provenance_map, rag.retriever.route_pointers)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=e.args[0]) from e


# The tier of every route above, as GET /schema reports it under `permissions`.
# Keys are "METHOD /path" exactly as the routes are declared (the `endpoints` map
# adds query hints such as "?limit="). read: safe to call unprompted. mutating:
# changes what every client gets, so ask first; POST /config is the only one (it
# moves the warm defaults, and persist=true rewrites config.yaml). A call that may
# reach a billed LLM is still read: billing is not a state change.
# tests/test_route_tiers.py fails when a route is added without a tier here.
ROUTE_PERMISSIONS = {
    "GET /health": "read",
    "GET /schema": "read",
    "GET /config": "read",
    "POST /config": "mutating",
    "GET /providers": "read",
    "GET /chunks/{chunk_id}": "read",
    "GET /stats": "read",
    "GET /outline": "read",
    "GET /outline/{source:path}": "read",
    "GET /omnisearch": "read",
    "POST /search": "read",
    "POST /graph/expand": "read",
    "POST /answer": "read",
    "POST /evidence_pack": "read",
    "POST /query": "read",
    "POST /query/stream": "read",
    "POST /compare/stream": "read",
    "POST /compare": "read",
    "GET /compare/options": "read",
    "GET /history": "read",
}


@app.get("/schema")
def schema() -> dict:
    """
    Machine-readable capability map so an agent can discover the knobs without
    reading the source. Presets/scopes reflect the live config.
    """
    rag = _rag()
    rerank_choices = list(RERANK_MODES)
    graph_lane = getattr(getattr(rag, "graph", None), "file_type", "canvas")
    graph_on = bool(getattr(getattr(rag, "graph", None), "enabled", False))
    # The reranker only holds a Laya scorer when retrieval.laya.enabled is on.
    laya_on = getattr(getattr(rag, "reranker", None), "laya_scorer", None) is not None
    generated_mode = getattr(rag, "generated_mode", None)
    warns = ("; warnings: names the request fields it ignored, if any (a coming release "
             "will refuse them with a 422)")
    retrieval_body = {
        "q": "str",
        "top_k": "1-50? (reranked chunks returned)",
        "dense_top_k": "1-200? (vector lane pool into RRF)",
        "sparse_top_k": "1-200? (BM25 lane pool into RRF)",
        "preset": "str? (name from the live presets map)",
        "profile": "str? (name from the live profiles map; it fills the fields you omit, but not "
                   "gate when you send gate_threshold or gate_scorer; an explicit null counts "
                   "as set, so the preset's or the configured value applies)",
        "auto_preset": "bool (false suppresses implicit code preset; default true)",
        "hyde": "bool?",
        "omnisearch": "bool?",
        "parent_context": "bool? (swap note chunks for full sections)",
        "neighbor_context": "bool? (add adjacent-page PDF context)",
        "hype": "bool? (question-matching lane; needs build_hype.py)",
        "rerank": f"{'|'.join(rerank_choices)}? (per-call method; laya is "
                  "EXPERIMENTAL and refused unless retrieval.laya.enabled)",
        "rerank_instruction": "str? (<=2000 chars) ranking criterion in plain "
                              "language, applied to the text the reranker "
                              "scores against. Reweights the candidate pool; "
                              "never filters it. Ignored by "
                              "rerank=lexical|none|laya. "
                              "\"\" disables a configured instruction for one call",
        "rerank_pool": "int? 0..500 (how many fused candidates, best first, reach the "
                       "reranker, in every decompose branch too; 0 = all, and never below "
                       "top_k. Unset follows the preset's, then retrieval.rerank_pool. A row "
                       "cut here cannot be returned, and a candidate found only by a "
                       "zero-weighted lane (lane_weights) ranks last in the fused order, so "
                       "it is cut first. The echo's rerank_pool is the cap applied "
                       "and reranked the pairs scored per branch)",
        "lane_weights": {
            "purpose": "per-lane RRF fusion weights; fused score is "
                       "sum(weight(lane) / (rrf_k + rank_in_lane))",
            "lanes": list(LANES),
            "default": "1.0 for every lane (plain unweighted RRF)",
            "merging": "merges LANE BY LANE over the preset's map and the "
                       "configured retrieval.lane_weights, so setting one "
                       "lane leaves the others untouched",
            "zero": "keeps the lane's candidates in the pool for the reranker "
                    "but drops its contribution to the fused order; it does "
                    "not disable the lane. Under rerank_pool, a candidate found "
                    "only by a zero-weighted lane ranks last in the fused order, "
                    "so the cap cuts it first",
            "errors": "an unknown lane name or a negative weight comes back "
                      "as HTTP 200 with an `error` that names it (on /query: "
                      "confidence ERROR, the same text as the answer); a "
                      "non-number fails request validation with HTTP 422. "
                      "Never a silent no-op",
        },
        "lanes": {
            "purpose": "restrict this call to a subset of the lanes; a lane "
                       "outside the list is not run at all (weights can only "
                       "down-weight a lane, never remove it)",
            "lanes": list(LANES),
            "default": "null — every lane that applies runs, as before",
            "restricts_only": "never forces a conditional lane on: "
                              "dense_code/sparse_code still need the code "
                              "preset, dense_scope/sparse_scope a detected "
                              "scope, omnisearch and hype their own switch, "
                              "routed generated_mode route. "
                              "Naming a lane with no trigger runs nothing",
            "embedding": "no query embedding is computed when no dense, "
                         "dense_code, dense_scope, hype or routed lane is left",
            "errors": "an empty list or an unknown lane name is an error that "
                      "names the problem, never a silent no-op; the echo's "
                      "lanes_requested and lanes_run show what ran",
        },
        "metadata_boost": "bool? (force the course/domain/tag metadata boost "
                          "on or off for this call; unset follows "
                          "retrieval.metadata_boost)",
        "scope_lanes": "bool? (force the dense_scope/sparse_scope lanes on or "
                       "off for this call; the scope is still detected and "
                       "echoed. Unset follows retrieval.scope_lanes)",
        "max_per_file": "int? 0..50 (at most this many chunks of one source "
                        "file in the final list, best first, backfilled if the "
                        "cap leaves fewer than top_k; 0 = no cap. Unset follows "
                        "retrieval.max_per_file)",
        "decompose": "bool? (query decomposition: one LLM call splits a multi-part "
                     "question into sub-queries, each retrieved and reranked on "
                     "its own, merged by reciprocal rank; an atomic question runs "
                     "unchanged. LLM errors are returned, not hidden; cannot be "
                     "combined with the gate. Unset follows "
                     "retrieval.decompose.enabled; the echo's decompose says what ran)",
        "gate": "bool? (force the post-rerank relevance gate on or off for this "
                "call; unset follows retrieval.relevance_gate.enabled. Chunks "
                "scoring below gate_threshold are dropped before generation, "
                "and when none survive /query abstains with the fixed 'nothing "
                "relevant' answer and no LLM call. The rerank_score scorer "
                "needs a scoring rerank mode: rerank=none is an error, not a "
                "pass-through. The echo's `gate` reports what it did)",
        "gate_threshold": "float? (finite; the gate's cutoff in the scorer's "
                          "own units, e.g. the active reranker's score scale. "
                          "Beats retrieval.relevance_gate.threshold, and sent "
                          "alone it turns the gate on for this call)",
        "gate_scorer": "str? (rerank_score | laya — the gate's scorer for this "
                       "call; unset follows retrieval.relevance_gate.scorer. "
                       "laya is EXPERIMENTAL and needs retrieval.laya.enabled. "
                       "A scorer other than the configured one needs its own "
                       "gate_threshold; an unknown name is an error)",
        "generated_mode": "drop|route? (generated chunks out of the evidence; off is "
                          "config-only; route is a 409 while the store held generated rows "
                          "at startup and no sidecar is loaded)",
        "source_file": "str? (restrict every lane to this file's primary chunks, any stored "
                       "spelling of its path, as GET /outline lists the sources; neighbor_context "
                       "pages stay inside too, and omnisearch does not run. The echo's "
                       "file_filter repeats it with pages, and its matched is false when the "
                       "store holds no primary chunk there: an unknown file, pages outside it, "
                       "or a map. Needs sparse_backend bm25s; /evidence_pack refuses it with "
                       "graph true)",
        "pages": "[first, last]? (with source_file only: the chunks whose pages overlap "
                 "first..last, 1 <= first <= last; a chunk without pages is outside)",
    }
    # The Navigator walk switches, on /graph/expand and /evidence_pack.
    walk_body = {
        "bridges": "bool? (null = graph.bridges) a canvas file node or Source: line "
                   "resolves to the chunks of the note or PDF page it cites; a PDF "
                   "needs #page=N, else it bridges nothing and is counted",
        "cross_canvas": "bool? (null = graph.cross_canvas) hop between canvases: "
                        "same-as titles, a shared file node, a file node -> .canvas",
        "wikilinks": "bool? (null = graph.wikilinks) follow [[wikilinks]] from a "
                     "reached note, outgoing only; the stem matches case-sensitively",
        "direction": "both|down|up? (null = graph.direction) down follows the "
                     "arrowhead, up goes against it; an edge drawn with no "
                     "arrowheads is followed only under both, one with two under any",
        "edge_types": "list[str]? 1-20 non-blank (null = graph.edge_types) follow only these "
                      "edge labels; same-as and bridges always pass",
    }
    return {
        "service": QUERY_SERVICE,
        "version": app.version,
        "permissions": dict(ROUTE_PERMISSIONS),
        "endpoints": {
            "GET /health": "readiness probe -> {ready: bool, state: "
                           "ready|loading|failed, error?}. `failed` means the "
                           "pipeline could not be built from the current "
                           "config; retrieval endpoints answer 503 with the "
                           "same reason",
            "GET /schema": "this machine-readable capability map",
            "GET /config": "live retrieval defaults, presets, active reranker "
                           "and generation provenance",
            "POST /config": "live-update retrieval defaults; persist defaults "
                            "to false. persist=true rewrites config.yaml and "
                            "requires operator authorization",
            "GET /providers": "configured generation backends, default models "
                              "and key readiness; never returns secret values",
            "GET /chunks/{chunk_id}?include_text=": "fetch one stable evidence "
                                                       "id returned by /search, "
                                                       "/query or /compare when "
                                                       "lookup_available=true",
            "GET /stats": "corpus size + per-domain/file-type breakdown, and "
                          "`latency`: p50/p95 total and per stage for each "
                          "endpoint over the recent calls (price a call first)",
            "GET /outline?limit=&offset=&domain=&course=": (
                "what the vault holds, for an agent that does not know it: groups "
                "[{domain, course, sources: [{source_file, file_type, chunks, pages}]}] of the "
                "primary sources (pages: the distinct pages indexed, null for none), paged over "
                f"sources (limit {_OUTLINE_LIMIT} by default, clamped to 1-{_OUTLINE_MAX}; offset "
                "from 0; total counts the sources matching domain, exactly, and course, as a "
                "substring in any case), and maps [{source_file, chunks}]: the generated files, "
                "whole and apart, which are not evidence. GET /outline/{source} outlines one "
                "file. Built when this API started; a restart refreshes it"),
            "GET /outline/{source}": (
                "one file's outline, by any stored spelling of its path: a source's chapters "
                "[{chapter, page_start, page_end, chunks}] (a PDF's ToC chapters in page order, "
                "one entry per run; a note's top-level headings, with null pages), or a map's "
                "{map: true, concepts: [{label, targets}]}, each concept with the primary spans "
                "{source_file, page_start, page_end} it cites ([] with no route sidecar loaded). "
                "404 for a file the index does not hold and for an agent-instruction file; 503 "
                "while no bm25 index is built"),
            "GET /omnisearch?q=&k=": "raw live-vault results (Obsidian must be open)",
            "POST /search": {
                "purpose": "retrieval only — chunks + labels + text; no LLM needed",
                "body": {
                    **retrieval_body,
                    "include_text": "0-6000 chars (default 1200)",
                    "max_sources": "int?",
                },
                "response": "stable evidence ids + origin ids, lookup support, "
                            "labels/text/scores, and an "
                            "effective retrieval/provenance echo" + warns,
            },
            "POST /graph/expand": {
                "experimental": True,
                "available": graph_on,
                "purpose": "Graph RAG mode — walk the hand-drawn edges of the "
                           f"{graph_lane} lane. "
                           "NO LLM: works with the generation proxy down. This "
                           "is the human-in-the-loop fork's option (c), raw "
                           "graph retrieval",
                "body": {
                    "q": "str? — seed by searching the graph lane",
                    "seeds": "list[str]? — seed from chunk ids of a previous "
                             "result. Exactly ONE of q/seeds; both is a 400",
                    "depth": "0-5? hops from the seed set",
                    "max_per_hop": "1-50? neighbours followed per node",
                    "max_total": "1-500? nodes in one traversal, seeds included",
                    "seed_top_k": "1-50? seeds taken from a query-seeded run",
                    "rerank": f"{'|'.join(rerank_choices)}? — orders "
                              "query-seeded seeds; ignored when seeds are given",
                    "include_text": "0-6000 chars (default 1200)",
                    **walk_body,
                },
                "response": "nodes (with depth + graph metadata), tree "
                            "(parent->child with each edge's label and "
                            "direction), cross_edges (edges back onto nodes "
                            "already reached — canvas graphs are cyclic), and "
                            "stats.truncated_at naming the cap that stopped "
                            "the walk. A direction is -> (away from the node), "
                            "<- (at it), -- (no arrowheads) or <> (both). With "
                            "any walk switch off its default, nodes and edges "
                            "carry a kind (canvas, note, bridge, same-as, "
                            "shares-bridge, opens-canvas, links-to), `paths` says "
                            "how each node was reached, and stats counts every "
                            "bridge, hop and miss. With a route sidecar loaded, "
                            "each generated node carries routed_ids, to send "
                            "/answer in its place: the first "
                            "retrieval.route.per_target primary chunks of each "
                            "span it cites, in page order, for at most "
                            "retrieval.route.max_targets spans (a cite with no "
                            "pages gives the file's first chunks, in document order)" + warns,
            },
            "POST /answer": {
                # /answer itself is not gated — it needs no graph — but it is
                # only reachable as a fork of a traversal, so a caller that
                # cannot traverse has nothing to feed it.
                "experimental": True,
                "available": True,
                "purpose": "grounded generation over a CALLER-SUPPLIED doc "
                           "set — no retrieval runs. The other half of graph "
                           "mode's fork: (a) merge = previous ids + graph ids, "
                           "(b) graph only = just the graph ids. Same call",
                "body": {
                    "q": "str",
                    "docs": "list[str] (1-100 chunk ids). An unknown id is a "
                            "400 — never a silently smaller context. Unless "
                            "generated_mode is off, generated ids are a 400 "
                            "naming them (ids) and, with a route sidecar "
                            "loaded, routes_to {id: [{source_file, page_start, "
                            "page_end}]} for each one it routes, listing only the "
                            "spans the store serves (one whose file is not "
                            "indexed, or with no primary row in its pages, is "
                            "what the routed lane counts in targets_missing; an "
                            "id left with none is omitted): the "
                            "full cited spans, as pages, not chunk ids (send a "
                            "/graph/expand node's routed_ids, each span's first "
                            "chunks, in the map's place)",
                    "provider": "str?", "model": "str?",
                    "max_tokens": "64-8192?",
                    "audit_mode": f"{'|'.join(AUDIT_MODES)}? (citation audit for this "
                                  "answer; null = generation.audit_mode)",
                    "profile": "str? (name from the live profiles map; no retrieval runs "
                               "here, so only its audit_mode applies)",
                    "include_text": "0-6000?", "max_sources": "int?",
                },
                "response": "the /query shape: answer, citations, sources, "
                            "generation provenance, verification, audit" + warns,
            },
            "POST /evidence_pack": {
                # Available without graph mode: only graph=true needs it.
                "experimental": True,
                "available": True,
                "purpose": "one call for a multi-part question: a search (plus, with "
                           "graph=true, a graph walk) per sub-question, merged into "
                           "evidence with provenance, coverage and gaps. NO LLM. "
                           "Indexed evidence only: every id is checkable with "
                           "GET /chunks/{id}",
                "body": {
                    **retrieval_body,
                    "q": "str — the question; searched alone when sub_questions is null",
                    "top_k": "1-50? evidence per sub-question (null = evidence_pack.top_k)",
                    "omnisearch": "refused when true: live excerpts are not indexed evidence",
                    "max_sources": "refused (400): top_k is per sub-question",
                    "sub_questions": "list[str]? at most evidence_pack.max_sub_questions; "
                                     "null = q alone",
                    "graph": "bool (default false); true walks the graph too and needs "
                             "graph mode, else a 503 naming graph.enabled. With source_file "
                             "or pages it is a 400: the walk leaves the file",
                    "min_score": "float? (null = evidence_pack.min_score) a floor in the "
                                 "reranker's units; needs a scoring rerank mode",
                    "include_text": "0-6000? chars per evidence item (null = "
                                    "evidence_pack.include_text)",
                    "depth": "0-5? (null = graph.max_depth)",
                    "max_per_hop": "1-50? (null = graph.max_per_hop)",
                    "max_total": "1-500? (null = graph.max_total)",
                    "seed_top_k": "1-50? (null = graph.seed_top_k)",
                    **walk_body,
                },
                "response": "question, sub_questions, evidence [{id, origin_id, text, "
                            "source, source_file, file_type, pages, heading, course, "
                            "provenance (authored|source|generated), score, via_path "
                            "([] for a direct hit or a routed page), found_via (the "
                            "maps that routed it, [{id, label}]), sub_questions}], "
                            "paths (the walk "
                            "paths some evidence uses), coverage {sub-question: [ids]}, "
                            "gaps (sub-questions with no evidence), generated_only "
                            "(sub-questions whose every evidence is generated), "
                            "provenance_mix, dropped_below_min_score, graph, retrieval "
                            "[{q, rerank_mode, timings, graph_stats, route (search "
                            "time), graph_route (the walk's own routing; graph=true "
                            "under route only)}], ms" + warns,
            },
            "POST /query": {
                "purpose": "full RAG: retrieve + grounded, cited answer",
                "body": {
                    **retrieval_body,
                    "provider": "str? (configured backend alias from /providers)",
                    "model": "str? (optional model override on that backend)",
                    "retrieve_only": "bool (skip generation)",
                    "include_text": "0-6000 chars?",
                    "max_sources": "int?",
                    "max_tokens": "64-8192? (answer output-token budget; the provider's "
                                  "thinking_headroom is added for a thinking model)",
                    "audit_mode": f"{'|'.join(AUDIT_MODES)}? (citation audit for this "
                                  "answer; null = generation.audit_mode; ignored with "
                                  "retrieve_only)",
                },
                "response": "answer/citations, stable evidence + origin ids, effective "
                            "retrieval echo, and generation "
                            "backend/protocol/model/usage provenance; verification and "
                            "citations[].supported: the audit's LLM pass, one call over the "
                            "answer and all its sources (null when that pass did not run; "
                            "supported is also null for a citation with no readable verdict); audit: the "
                            "citation audit (null when its mode is off or no source "
                            "reached the generator)" + warns,
                "confidence_values": ["HIGH", "MEDIUM", "LOW", "UNKNOWN",
                                      "RETRIEVE_ONLY", "ERROR"],
            },
            "POST /query/stream": {
                "purpose": "POST /query as Server-Sent Events (text/event-stream), for a "
                           "client that shows the answer while it is written",
                "body": "the same as POST /query",
                "events": {
                    "retrieval": "once, before generation: {sources, retrieval}, the shapes "
                                 "/query returns (no source is marked cited yet)",
                    "delta": "zero or more: {text}, display text as the model writes it: "
                             "no <think> block and no CONFIDENCE line (done stays the "
                             "authority)",
                    "done": "once, last: the complete POST /query object; "
                            "generation.streamed is false when the text came in one piece",
                    "error": "terminal, in place of done: {error, status}; status is the "
                             "HTTP-style code (400, 409, 500) or the provider's own, else null",
                },
                "retrieve_only": "retrieval then done, no delta",
                "keepalive": "an SSE comment line every 15 s",
            },
            "POST /compare/stream": {
                "purpose": "POST /compare as Server-Sent Events: the branches' answers "
                           "stream side by side",
                "body": "the same as POST /compare (the same 400s before the stream opens)",
                "events": {
                    "branch_retrieval": "per branch, in request order, as its retrieval "
                                        "finishes: {branch, sources, retrieval}",
                    "branch_delta": "zero or more per query-mode branch, interleaved across "
                                    "branches: {branch, text}, display text as on "
                                    "/query/stream",
                    "branch_done": "once per branch: {branch, row}, that branch's /compare row",
                    "done": "once, last: the complete POST /compare response",
                    "error": "terminal, in place of done, for a failure of the whole request "
                             "(409 route, 500): {error, status}; a branch's own failure is "
                             "in its branch_done row",
                },
                "keepalive": "an SSE comment line every 15 s",
            },
            "POST /compare": {
                "purpose": "bounded query tree across presets, retrieval "
                           "methods and configured generation backends",
                "body": {
                    "q": "str",
                    "mode": "search|query (default search)",
                    "branches": f"{_BRANCH_MIN}-{_BRANCH_MAX} branches; "
                                f"generated query mode is capped at "
                                f"{_BRANCH_MAX_QUERY}",
                    "branch": {
                        "id": "stable unique branch id",
                        "label": "str?",
                        **{k: v for k, v in retrieval_body.items() if k != "q"},
                        "provider": "str?",
                        "model": "str?",
                    },
                    "include_text": "0-6000 chars",
                    "max_sources": "int?",
                    "max_tokens": "64-8192? (query mode)",
                    "audit_mode": f"{'|'.join(AUDIT_MODES)}? (query mode: every "
                                  "branch's citation audit; null = generation.audit_mode)",
                },
                "response": "per-branch results plus effective-evidence and "
                            "origin-chunk membership/ranks, common/unique ids "
                            "and pairwise overlap; raw scores are intentionally "
                            "not compared" + warns,
                "evidence_reuse": "branches differing only by provider/model "
                                  "reuse the exact same retrieved chunks",
                "concurrency": "retrieval runs branch by branch; query-mode "
                               "generation then runs concurrently, one worker per "
                               "branch, and each row's generation.ms is its own "
                               "call's time",
                "options": "GET /compare/options returns branch sets you can "
                           "post as-is, per dimension",
            },
            "GET /compare/options": "ready-to-post /compare branches per "
                                    "dimension (preset / profile / reranker / provider "
                                    "/ model), with the real branch caps and the "
                                    "reason any backend is unavailable",
            "GET /history?limit=": "last /search, /query and /compare calls "
                                   "(newest first): caller knobs, effective "
                                   "retrieval echo, confidence and timing",
        },
        "ingestion": "this API is read-only over the corpus. Web fetch "
                     "(URL -> staged .md or printed .pdf), file conversion, "
                     "ingest and index jobs live on the management console "
                     "(:8052) — GET :8052/api/schema for that capability map.",
        "presets": {name: dict(vals) for name, vals in (rag.presets or {}).items()},
        "profiles": {name: dict(vals) for name, vals in _STATE.get("profiles", {}).items()},
        "profile_order": "per call, an explicit request field beats the profile, which beats the "
                         "preset, which beats the configured defaults: a profile says how much "
                         "work to spend, a preset what shape the question has",
        "rerank_modes": rerank_choices,
        "provenance": {
            "retrieval": "effective preset/mode/reranker model/max length and "
                         "lane/context decisions",
            "generation": "configured backend alias, wire protocol, model (asked for) and "
                          "usage; on a generated answer also served_model (who answered), "
                          "fallback {from, to} or null, stop_reason, and truncated (true = "
                          "cut off at max_tokens)",
            "sources": "stable evidence ids support overlap comparison; "
                       "origin_id preserves the indexed child and "
                       "lookup_available gates GET /chunks",
            "chunk_origin": {
                "values": list(PROVENANCE),
                "field": "provenance, on every source, evidence item and "
                         "/graph/expand node",
                "rule": ["a stored provenance: generated -> generated",
                         "a source_file under provenance.generated_paths, an "
                         "agent-instruction file or a canvas.generated_markers "
                         "canvas -> generated",
                         "any other stored provenance",
                         "provenance.by_file_type",
                         "authored"],
            },
            "generated_mode": {
                "config_key": "retrieval.generated_mode",
                "active": generated_mode,
                "modes": {
                    "off": "generated chunks compete as evidence; config only, "
                           "so a per-call off is a 422",
                    "drop": "generated chunks are kept out of every evidence "
                            "path. The dense and sparse lanes refill with primary "
                            "chunks (a tantivy sparse backend only within "
                            "retrieval.tantivy_filter_pool); HyPE and Omnisearch "
                            "results lose theirs with no refill. /answer refuses "
                            "a generated id with a 400 naming it",
                    "route": "drop, plus generated hits route: the primary pages "
                             "they cite (the route pointer sidecar) join the pool "
                             "through the routed lane, and each such source's "
                             "found_via names the maps that routed it. Needs the "
                             "retrieval.route block. Needs sparse_backend: bm25s. "
                             "While the store held generated rows at startup and "
                             "no sidecar is loaded, a per-call "
                             "route is a 409 and a configured route refuses to "
                             "start; with zero generated rows it starts without "
                             "one. Build it with `python main.py route-pointers` "
                             "(or the route_pointers job), then restart; `route` "
                             "beside these modes is its coverage",
                },
                # Generated ids in the store vs in the sidecar: {generated_rows,
                # with_pointers, sidecar (the loaded path)}; None = not computed.
                "route": getattr(rag, "route_coverage", None),
            },
        },
        # Which endpoints are NOT part of the stable contract, and whether
        # each is switched on right now. A 503 already explains itself when a
        # disabled endpoint is called; this is so an agent can plan without
        # calling it first, and so "experimental" is discoverable rather than
        # implicit.
        "experimental": {
            "purpose": "features that are built and tested but not yet part of "
                       "the default workflow. Flagged OFF by default; the "
                       "console's Settings > Experimental features panel is "
                       "the switch, and each flag lives in config.yaml",
            "features": {
                "graph_rag": {
                    "config_key": "graph.enabled",
                    "enabled": graph_on,
                    "endpoints": ["POST /graph/expand", "POST /answer", "POST /evidence_pack"],
                    "unmeasured": "the walk's effect has not been scored "
                                  "against the shipped generated_mode on "
                                  "labelled question sets, so whether it adds "
                                  "evidence that plain search under that mode "
                                  "lacks is not known",
                    "when_off": "POST /graph/expand answers 503 with the "
                                "config key to set; /query and /search are "
                                "unaffected and the "
                                f"{graph_lane} lane still competes in "
                                "ordinary retrieval",
                },
                "laya_rerank": {
                    "config_key": "retrieval.laya.enabled",
                    "enabled": laya_on,
                    "endpoints": ["POST /search", "POST /query", "POST /compare"],
                    "unmeasured": "it has never been scored against the eval "
                                  "sets, so whether it ranks better than the "
                                  "default reranker is not known",
                    "when_off": "rerank=laya (and gate_scorer=laya) is refused "
                                "with an error naming retrieval.laya.enabled, "
                                "never answered by another reranker; every "
                                "other rerank mode is unaffected",
                },
            },
        },
        "compare_branch_limits": {"min": _BRANCH_MIN, "max": _BRANCH_MAX,
                                  "max_query_mode": _BRANCH_MAX_QUERY},
        "auto_preset": "the 'code' preset self-applies on code-intent queries "
                       "when present; send auto_preset=false for a config-only "
                       "baseline",
        "scope_routing": "queries naming a subject area ('in the security "
                         "policies') or a content type ('in the reference "
                         "books') get reserved retrieval lanes automatically — "
                         "just name them in q",
        "example_cmd": (
            'curl.exe -s -X POST http://127.0.0.1:8051/search -H '
            '"Content-Type: application/json" -d '
            '"{\\"q\\": \\"how did I tune mBERT in my capstone\\", '
            '\\"top_k\\": 8}"'
        ),
    }
