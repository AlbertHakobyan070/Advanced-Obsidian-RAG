"""
runner.py — score labelled questions per named pipeline configuration, in-process.

One RAGPipeline is built (or handed in) and a configuration is just a dict of
search() keyword overrides, so the embedding model, the Chroma collection and
the BM25 payload load once for the whole run. No HTTP: that would put network
noise in the latency numbers and cannot reach config-only components.

Decisions that live here, each for a reason:

  The test split is sealed. `test` and `all` (which contains test) refuse to run
  without unseal_test, and every opening is appended to the ledger BEFORE the
  first search, so the log says a run started even if it never finishes. A
  refused run writes nothing at all.

  Records are written as the run goes: run.json first (status "running", with
  everything that was measured: code, config, index, question set), then one
  flushed per_query.jsonl row per (question, config), then summary.json and
  report.md, then run.json again with the final status. A crash leaves the rows
  already written and a run.json saying "failed" and why — never a stale
  "running". A run directory is never reused; a clash raises.

  A question that fails is a ROW, not an abort: the exception text is recorded
  as `error`, the row has no metrics, the summary counts it, the CLI exits
  non-zero. Anything that goes wrong outside search() (a broken echo contract,
  a bug here) is not the question's fault and propagates.

  `lanes == []` scores 0 without searching: the factorial's empty-lane
  combinations mean "no retrieval at all". search() would rightly reject an
  empty lane set as a typo, so the runner never asks it.

  HyDE is cached for the run. Its drafts come from an LLM at temperature 0.3, so
  without the disk cache two runs of one configuration retrieve different text
  and any comparison between configurations is noise.

  A `reranker:` key (max_length, backend, onnx_file) is the bench's own, never a
  search() override: the arm's rows run under a reranker of its own, built from a
  copy of the config carrying those values (so the Reranker's own checks apply),
  swapped in for each search and put back after it, so an alternate reranker can
  sit beside the shipped one in one process and one run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from eval.bench.configs import BASELINES, GATE_PAIRS
from eval.bench.fingerprint import config_digest, git_state, index_fingerprint, knowledge_maps_digest
from eval.bench.metrics import gold_only_via, hop_recall, retrieval_metrics
from eval.bench.questions import AUTHORS, STRATEGIES, SUITES, TIERS, question_to_dict
from eval.bench.relevance import Judged, judge
from eval.bench.report import render
from eval.bench.route_strata import STRATA_PREFIXES
from eval.bench.stats import bootstrap_ci, mcnemar_exact, paired_diff_ci, paired_ratio_ci, percentiles
from src.retrieval.hyde_cache import HydeCache
from src.retrieval.reranker import Reranker
from src.utils.config_loader import Config
from src.utils.provenance import RouteUnavailableError
from src.utils.timing import ROUTE_KEYS

# Anchored at the checkout, not the working directory: the ledger is the audit
# trail of the sealed split, and a run started from another directory must not
# quietly start a second one.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = REPO_ROOT / "eval" / "runs"
DEFAULT_LEDGER = REPO_ROOT / "eval" / "test_ledger.jsonl"

SEED = 0                          # bootstrap seed; recorded in run.json
SPLITS = ("dev", "test", "all")
SEALED = ("test", "all")
# A named configuration's `reranker:` spec: key -> (type, the retrieval.* key it stands in for
# in the copy of the config that the arm's own reranker is built from).
SPEC_KEYS = {"max_length": (int, "cross_encoder_max_length"), "backend": (str, "cross_encoder_backend"),
             "onnx_file": (str, "cross_encoder_onnx_file")}


class SealedSplitError(PermissionError):
    """A run would open the sealed test split without unseal_test."""


class RunSetupError(ValueError):
    """The run as specified cannot start: nothing to run, or a bad argument."""


@contextmanager
def _quiet_src_logs(quiet: bool):
    """Raise the `src` loggers to WARNING for the duration: 64 configurations of
    hundreds of questions of per-search INFO lines would bury the progress lines
    and bloat logs/rag.log. It only ever RAISES the threshold (a config that
    already logs less stays that quiet) and puts back exactly what was set."""
    lg = logging.getLogger("src")
    before = lg.level
    if quiet:
        lg.setLevel(max(lg.getEffectiveLevel(), logging.WARNING))
    try:
        yield
    finally:
        lg.setLevel(before)


@contextmanager
def _swapped(rag, reranker):
    """rag.reranker is `reranker` inside the block and the pipeline's own again after
    it, exception or not; None leaves it alone (a stand-in pipeline may have none)."""
    if reranker is None:
        yield
        return
    own, rag.reranker = rag.reranker, reranker
    try:
        yield
    finally:
        rag.reranker = own


def _reranker_specs(configs) -> dict[str, tuple]:
    """config name -> its `reranker:` spec as sorted (key, value) pairs, for the configs
    that carry one. The gate and the graph walk hold their own reference to the
    pipeline's reranker (its Laya scorer, the walk's seed ordering), so an arm running
    either under a spec would measure a mix of two rerankers: refused, like a bad spec."""
    out = {}
    for name, o in configs:
        if "reranker" not in o:
            continue
        spec = o["reranker"]
        if not isinstance(spec, dict):
            raise RunSetupError(f"config {name!r}: reranker must be a mapping of "
                                f"{', '.join(SPEC_KEYS)}, got {spec!r}")
        if not spec:
            raise RunSetupError(f"config {name!r}: an empty reranker spec changes nothing: set "
                                f"{', '.join(SPEC_KEYS)}, or drop the key")
        unknown = sorted(str(k) for k in spec if k not in SPEC_KEYS)
        if unknown:
            raise RunSetupError(f"config {name!r}: unknown reranker key(s) {', '.join(unknown)}; "
                                f"known: {', '.join(SPEC_KEYS)}")
        for k, v in spec.items():
            if isinstance(v, bool) or not isinstance(v, SPEC_KEYS[k][0]):
                raise RunSetupError(f"config {name!r}: reranker.{k} must be {SPEC_KEYS[k][0].__name__}, "
                                    f"got {v!r}")
        if ("graph" in o or o.get("gate") or o.get("gate_threshold") is not None
                or o.get("gate_scorer") is not None):
            raise RunSetupError(f"config {name!r}: a reranker spec cannot be combined with the relevance gate "
                                f"or a graph walk (both hold the pipeline's own reranker): drop graph, "
                                f"gate_threshold and gate_scorer, and leave gate false or unset")
        out[name] = tuple(sorted(spec.items()))
    return out


def _spec_reranker(cfg, name: str, spec: tuple):
    """The arms' own reranker for one spec: Reranker.from_config over a copy of the config
    whose retrieval.cross_encoder_* keys carry the spec (the reembed config_for_collection
    pattern), so the Reranker's own checks apply to it: the backend, onnx on a pinned
    device, max_length against the model's context. `name` is the first arm naming it."""
    data = copy.deepcopy(cfg.as_dict())
    retrieval = data.setdefault("retrieval", {})
    for k, v in spec:
        retrieval[SPEC_KEYS[k][1]] = v
    try:
        r = Reranker.from_config(Config(data, cfg.project_root))
    except ValueError as e:
        keys = ", ".join(f"reranker.{k}" for k, _ in spec)
        raise RunSetupError(f"config {name!r}: {keys} fails the reranker's own check: {e}") from e
    if "onnx_file" in dict(spec) and r.backend != "onnx":
        raise RunSetupError(f"config {name!r}: reranker.onnx_file is read by the onnx backend only, and "
                            f"this arm's is {r.backend!r}: add backend: onnx, or drop onnx_file")
    return r


def _check_spec_arm(rag, name: str, o: dict, reranker) -> None:
    """A spec arm must rerank with the cross-encoder (its `rerank`, else retrieval.rerank_mode),
    the one mode a spec changes, and must not gate: the relevance gate, configured on or not,
    holds the pipeline's own Laya scorer. Either way the arm would carry a name it did not earn."""
    mode = str(o.get("rerank") or reranker.mode).lower()
    if mode != "cross_encoder":
        raise RunSetupError(f"config {name!r}: a reranker spec applies to rerank: cross_encoder only, and "
                            f"this arm reranks with {mode!r}: set rerank: cross_encoder, or drop the spec")
    gate = getattr(rag, "gate", None)
    if gate is not None and gate.is_on(o.get("gate"), o.get("gate_threshold"), o.get("gate_scorer")):
        raise RunSetupError(f"config {name!r}: the relevance gate is on for this arm "
                            f"(retrieval.relevance_gate in config.yaml), and it holds the pipeline's own "
                            f"reranker: set gate: false on the arm")


def _select(questions, split: str) -> list:
    live = [q for q in questions if q.provenance.get("status") != "rejected"]
    return live if split == "all" else [q for q in live if q.split == split]


def _questions_digest(questions) -> str:
    # default=str: a hand-typed `reviewed_at: 2026-10-05` loads as a date, which json cannot dump.
    blob = json.dumps([question_to_dict(q) for q in sorted(questions, key=lambda q: q.id)],
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _ledger_count(ledger: Path) -> int:
    if not ledger.exists():
        return 0
    return sum(1 for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip())


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _write_json(path: Path, obj) -> None:
    # Temp + replace: run.json is rewritten at the end, and a crash in the middle
    # of that write must not cost the record of the run.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _run_one(rag, q, name: str, overrides: dict, *, answer_k: int | None = None,
             strict_llm: bool = False, reranker=None) -> dict:
    """One question under one configuration. `answer_k` set = also generate an
    answer from the first answer_k chunks of the final list. `strict_llm` = the
    LLM is a replay store (--llm): HyDE swallows LLM errors by design and falls
    back to the raw question, which under a fixed LLM is a broken run, not a
    degraded one, so that row becomes an error. `reranker` (a spec arm's own) is
    rag.reranker for this row's search only."""
    row = {"qid": q.id, "config": name, "suite": q.suite, "tier": q.tier, "split": q.split,
           "author": q.provenance.get("author"), "answerable": q.answerable, "strategy": q.strategy,
           "ids": [], "files": [], "match": [], "doc_match": [],
           "timings": {}, "lanes_run": {}, "cold": False, "hyde_cache": None}
    lanes = overrides.get("lanes")
    if lanes is not None and len(lanes) == 0:
        row["skipped"] = "no lanes"
        if q.answerable:
            row["metrics"] = retrieval_metrics(Judged([], []), q.gold)     # all 0.0
        return row
    try:
        with _swapped(rag, reranker):
            if "graph" in overrides:              # the graph ablation: search, walk, union rerank
                rest = {k: v for k, v in overrides.items() if k != "graph"}
                docs, info = rag.graph_search(q.question, graph=overrides["graph"], **rest)
            else:
                docs, info = rag.search(q.question, **overrides)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        return row
    metas = [d.metadata for d in docs]
    j = judge(metas, q.gold)
    row.update(ids=[d.id for d in docs], files=[m.get("source_file") for m in metas],
               match=[sorted(s) for s in j.matches], doc_match=[sorted(s) for s in j.doc_matches],
               timings=info["timings"], lanes_run=info["lanes_run"], cold=info["cold"],
               hyde_cache=info["hyde_cache"],
               # pairs the reranker scored per branch, and the fused pool they came from
               reranked=info["reranked"], candidates=info["candidates"],
               # what scored the row (None outside cross_encoder); .get: stand-in echoes lack it
               reranker={"backend": info.get("reranker_backend"),
                         "max_length": info.get("reranker_max_length")})
    if info.get("graph"):
        # Credit the walk only with its own chunks (not the query seeds) and only with
        # gold the search's own top 10, before the union rerank, did not hold.
        g = info["graph"]
        added = set(g["added_ids"])
        flagged = [d.id in added for d in docs]
        searched = judge(g["search_metas"], q.gold).matches if q.answerable else []
        row["graph"] = {"walk": g["walk"], "added": len(g["added_ids"]), "added_in_final": sum(flagged),
                        "gold_via_graph": (gold_only_via(j.matches, flagged, q.gold, 10, searched=searched)
                                           if q.answerable else 0),
                        "seeded": len(g["seed_ids"]),
                        "provenance": dict(Counter(g["provenance"]))}
    if info.get("decompose"):
        row["decompose"] = info["decompose"]
    if "route" in info:                       # set by search() under generated_mode route only
        row["route"] = info["route"]
    if strict_llm and info["hyde_cache"] == "error":
        row["error"] = "HyDE got no draft from the replay store (ReplayMiss); the row is not scored"
        return row
    if answer_k:
        try:
            ans = rag.generator.generate(q.question, docs[:answer_k])
        except Exception as e:
            row["error"] = f"answer: {type(e).__name__}: {e}"
            return row
        row["answer"] = {"text": ans.text, "confidence": ans.confidence,
                         "cited": [c.number for c in ans.citations],
                         # the sources the generator really sent: max_context_chars can cut the last ones
                         "k": len(ans.sources), "stop_reason": ans.stop_reason,
                         "sources_dropped": ans.sources_dropped, "usage": ans.usage}
    if q.answerable:
        row["metrics"] = retrieval_metrics(j, q.gold)
        if any(g.hop is not None for g in q.gold):
            row["hop_recall"] = hop_recall(j.matches, q.gold, 10)
    return row


# --- summary ------------------------------------------------------------------------

def _agg(rows: list[dict]) -> dict:
    """{metric: {mean, lo, hi, n}} over rows that carry metrics; {} when none do."""
    if not rows:
        return {}
    out = {}
    for metric in rows[0]["metrics"]:
        mean, lo, hi = bootstrap_ci([r["metrics"][metric] for r in rows], seed=SEED)
        out[metric] = {"mean": mean, "lo": lo, "hi": hi, "n": len(rows)}
    return out


def _by(rows: list[dict], key: str, order) -> dict:
    out = {}
    for group in order:
        agg = _agg([r for r in rows if r[key] == group])
        if agg:
            out[group] = agg
    return out


def _latency(rows: list[dict]) -> dict:
    """Per stage over WARM rows. A cold row paid for loading the index or the
    cross-encoder, a one-off spike that belongs beside the percentiles, not in
    them. Rows that never searched (skipped, failed) have no timings."""
    stages: dict[str, list[float]] = {}
    for r in rows:
        if r["cold"] or not r["timings"]:
            continue
        for stage, ms in r["timings"].items():
            stages.setdefault(stage, []).append(ms)
    return {stage: {**percentiles(v), "n": len(v)} for stage, v in stages.items()}


def _graph(rows: list[dict]) -> dict:
    """Means over the error-free rows that went through graph_search: the chunks the walk
    added, how many of them the union rerank kept, the query seeds its seeding added, and
    the generated share of the final list (an empty list has none); the required gold only
    walked chunks found, per answerable question like every metric (None when none was
    scored)."""
    g = [r["graph"] for r in rows]
    out = {k: sum(x[k] for x in g) / len(g) for k in ("added", "added_in_final", "seeded")}
    scored = [r["graph"]["gold_via_graph"] for r in rows if "metrics" in r]
    out["gold_via_graph"] = sum(scored) / len(scored) if scored else None
    shares = [x["provenance"].get("generated", 0) / (sum(x["provenance"].values()) or 1) for x in g]
    out["generated_share"] = sum(shares) / len(g)
    return out


def _by_hop(rows: list[dict]) -> dict:
    """{hop: {mean, n}} of recall@10, in hop order; a row counts toward the hops its gold names."""
    per: dict[str, list[float]] = {}
    for r in rows:
        for hop, v in r.get("hop_recall", {}).items():
            per.setdefault(hop, []).append(v)
    return {hop: {"mean": sum(v) / len(v), "n": len(v)}
            for hop, v in sorted(per.items(), key=lambda kv: int(kv[0]))}


def _by_prefix(scored: list[dict]) -> dict:
    """{stratum: {"ALL": agg, suite: agg, ...}} over the route strata (qid prefix). Rows carry
    no prefix key, so each stratum is filtered here and then grouped like by_suite."""
    out = {}
    for p in STRATA_PREFIXES:
        rows = [r for r in scored if r["qid"].split("-")[0] == p]
        out[p] = {"ALL": _agg(rows), **_by(rows, "suite", SUITES)}
    return out


def _warm_timings(rows: list[dict]) -> dict[str, dict]:
    """qid -> timings of the rows that searched warm and without an error."""
    return {r["qid"]: r["timings"] for r in rows if not r["cold"] and r["timings"] and "error" not in r}


def _paired(rows_a: list[dict], rows_b: list[dict]) -> dict | None:
    """B minus A over the questions BOTH scored: the per-question difference has
    far less variance than two independent means. `latency` is B over A per
    question, the median ratio and its CI, over the questions both ran warm and
    without an error (answerable or not): the total, and the rerank span unless an
    arm lacks it or A's is 0 ms on one of them (a `rerank: none` span rounds to 0,
    and a ratio to 0 is undefined). No such question: no `latency`."""
    a = {r["qid"]: r["metrics"] for r in rows_a if "metrics" in r}
    b = {r["qid"]: r["metrics"] for r in rows_b if "metrics" in r}
    qids = [q for q in a if q in b]
    if not qids:
        return None
    mean, lo, hi = paired_diff_ci([a[q]["ndcg@10"] for q in qids],
                                  [b[q]["ndcg@10"] for q in qids], seed=SEED)
    only_b = sum(1 for q in qids if a[q]["hit@5"] == 0.0 and b[q]["hit@5"] == 1.0)
    only_a = sum(1 for q in qids if a[q]["hit@5"] == 1.0 and b[q]["hit@5"] == 0.0)
    out = {"n": len(qids), "ndcg@10": {"mean": mean, "lo": lo, "hi": hi},
           "hit@5_mcnemar_p": mcnemar_exact(only_b, only_a)}
    ta, tb = _warm_timings(rows_a), _warm_timings(rows_b)
    timed = [q for q in ta if q in tb]
    if timed:
        out["latency"] = {"n": len(timed)}
        for span in ("total", "rerank"):
            if all(span in ta[q] and span in tb[q] and ta[q][span] > 0 for q in timed):
                ratio = paired_ratio_ci([ta[q][span] for q in timed], [tb[q][span] for q in timed], seed=SEED)
                out["latency"][f"{span}_ratio"] = dict(zip(("median", "lo", "hi"), ratio))
    return out


def summarise(rows_by_config: dict[str, list[dict]]) -> dict:
    """Per configuration: overall / by_suite / by_author / by_tier metric CIs over
    answerable rows without an error, warm latency percentiles, cold_rows, errors;
    and, for each BASELINES pair (neighbouring ladder rungs, the routing variants
    against F-full, H-on against H-off) that both ran, `paired` on the later one.
    by_author keeps drafted questions (`draft`) apart from hand-written ones
    (`owner`), so a gap between the two shows instead of averaging away.
    by_strategy, graph, by_hop and route appear only when some row carries that data,
    by_prefix only when every scored question is in a route stratum and both strata
    occur, and paired_also only for a GATE_PAIRS pair that both ran (GM-route against
    GM-off), so the summary of a run without graph or route questions or configs is
    what it always was. route = the mean of each routed-lane count over the error-free
    rows that carry one, like graph."""
    summary = {}
    for name, rows in rows_by_config.items():
        scored = [r for r in rows if "metrics" in r]
        summary[name] = {
            "overall": _agg(scored), "by_suite": _by(scored, "suite", SUITES),
            "by_author": _by(scored, "author", AUTHORS),
            "by_tier": _by(scored, "tier", TIERS), "latency": _latency(rows),
            "cold_rows": sum(1 for r in rows if r["cold"]),
            "errors": sum(1 for r in rows if "error" in r),
        }
        if any(r.get("strategy") for r in scored):   # .get: hand-built rows may predate the key
            summary[name]["by_strategy"] = _by(scored, "strategy", STRATEGIES)
        walked = [r for r in rows if "graph" in r and "error" not in r]
        if walked:
            summary[name]["graph"] = _graph(walked)
        if any("hop_recall" in r for r in scored):
            summary[name]["by_hop"] = _by_hop(scored)
        routed = [r["route"] for r in rows if "route" in r and "error" not in r]
        if routed:
            summary[name]["route"] = {k: sum(x[k] for x in routed) / len(routed) for k in ROUTE_KEYS}
        if {r["qid"].split("-")[0] for r in scored} == set(STRATA_PREFIXES):
            summary[name]["by_prefix"] = _by_prefix(scored)
    for b, a in BASELINES.items():
        if a in rows_by_config and b in rows_by_config:
            paired = _paired(rows_by_config[a], rows_by_config[b])
            if paired:
                summary[b]["paired"] = {"vs": a, **paired}
    for b, a in GATE_PAIRS.items():
        if a in rows_by_config and b in rows_by_config:
            paired = _paired(rows_by_config[a], rows_by_config[b])
            if paired:
                summary[b]["paired_also"] = [{"vs": a, **paired}]
    return summary


# --- the run ------------------------------------------------------------------------

def _warm_up(rag, configs, rerankers: dict) -> None:
    """One discarded search per distinct rerank mode, before anything is timed. The
    first embed and the first rerank in a process pay one-off costs (kernel and
    tokenizer initialisation as well as the lazy loads) — measured at ~5 s on the
    first "warm" row of a live run — and the cold flag does not see all of them. Each
    distinct `reranker:` spec (`rerankers`: config name -> its reranker) adds one
    under its own reranker, which loads its own model. A
    route arm adds one route-mode search with its lanes: the first routed retrieve()
    builds the store's per-file row index. Like every warm call it fails the run here,
    before any row is timed, when the store cannot route; a missing sidecar fails it as
    a RunSetupError naming the build."""
    modes = {o.get("rerank") for _, o in configs if o.get("lanes") != []}
    for mode in sorted(modes, key=str):
        kw = {"hyde": False, "top_k": 1}
        if mode is not None:
            kw["rerank"] = mode
        rag.search("warm-up", **kw)
    warmed = set()
    for name, o in configs:
        r = rerankers.get(name)
        if r is None or id(r) in warmed or o.get("lanes") == []:
            continue
        warmed.add(id(r))
        kw = {"hyde": False, "top_k": 1}
        if o.get("rerank") is not None:
            kw["rerank"] = o["rerank"]
        with _swapped(rag, r):
            rag.search("warm-up", **kw)
    walk = next((o for _, o in configs if o.get("graph") is not None), None)
    if walk is not None:
        # the first walk with cross_canvas on builds the canvas index (a read of the whole lane).
        # It reranks with the walking arm's own mode: graph_search refuses rerank "none" (a
        # walk's chunks would all be cut), so inheriting retrieval.rerank_mode would fail the
        # whole run on an install configured without a reranker, before any arm ran.
        kw = {"rerank": walk["rerank"]} if walk.get("rerank") is not None else {}
        rag.graph_search("warm-up", graph={"bridges": True, "cross_canvas": True, "wikilinks": True},
                         hyde=False, top_k=1, **kw)
    route = next((o for _, o in configs if o.get("generated_mode") == "route" and o.get("lanes") != []), None)
    if route is not None:
        try:
            rag.search("warm-up", hyde=False, top_k=1, generated_mode="route", lanes=route.get("lanes"))
        except RouteUnavailableError as e:
            # The bench builds its own pipeline, which loads the sidecar at start: the
            # 409's "restart :8051" does not apply here.
            raise RunSetupError(
                "a generated_mode route configuration needs the route pointer sidecar "
                "(retrieval.route.pointers_file), and the store holds generated rows with "
                "none loaded: build it with python main.py route-pointers, then re-run the "
                "bench (no :8051 restart needed)") from e


def run_bench(cfg, questions, configs, *, split: str = "dev", unseal_test: bool = False,
              out_root: Path = DEFAULT_RUNS, rag=None, ledger: Path = DEFAULT_LEDGER,
              progress=print, limit: int | None = None, quiet_logs: bool = True,
              warmup: bool = False, llm=None, answers: bool = False,
              interleave: bool = False) -> Path:
    """Run `configs` ([(name, search-overrides)]) over the selected `questions`
    and return the run directory. `split` is dev | test | all; test and all need
    `unseal_test`. `limit` keeps the first N questions AFTER the split filter.
    `progress` is called once per finished configuration with one line of text.
    `llm` (a ReplayLLM) replaces the LLM of HyDE and the generator for the whole
    run. `answers` also generates an answer per row from the production number
    of chunks (retrieval.rerank_top_k), for the judge to grade. `interleave` runs
    every configuration on a question before the next question, in a seeded
    random order per question, so a slow minute hits every arm alike (the latency
    A/B); each configuration's rows keep question order, per_query.jsonl is in
    run order, and every configuration finishes (and reports progress) at the end.
    """
    if split not in SPLITS:
        raise RunSetupError(f"split must be one of {', '.join(SPLITS)}, got {split!r}")
    if split in SEALED and not unseal_test:
        raise SealedSplitError(
            f"split {split!r} opens the sealed test split: pass --unseal-test to run it "
            f"(every opening is appended to {ledger})")
    if not configs:
        raise RunSetupError("no configurations to run")
    names = [n for n, _ in configs]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise RunSetupError(f"duplicate config name(s) {', '.join(dupes)}: rows are keyed by name")
    specs = _reranker_specs(configs)
    if limit is not None and limit < 1:
        raise RunSetupError(f"limit must be at least 1, got {limit}")
    selected = _select(questions, split)
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        # a rejected question never gets a split, so it is not what `bench split` would fix
        unsplit = sum(1 for q in _select(questions, "all") if q.split is None)
        raise RunSetupError(
            f"no questions to run: split {split!r} selects none of the {len(questions)} given"
            + (f" ({unsplit} have no split yet: run `main.py bench split`)" if unsplit else ""))

    try:
        git = git_state(REPO_ROOT)
    except (RuntimeError, OSError) as e:           # no git binary, or no .git (the Docker image)
        raise RunSetupError(f"the bench needs a git checkout of the repository: a run is named by "
                            f"its commit, and {REPO_ROOT} has none ({e})") from e
    started = datetime.now()
    run_id = f"{started:%Y%m%d-%H%M%S}-{git['sha'][:7]}"
    if rag is None:
        from src.pipeline import RAGPipeline          # heavy: torch, chroma, the models
        rag = RAGPipeline.from_config(cfg)
    # A walk that names no edge_types inherits graph.edge_types, and a per-call walk cannot
    # ask for "every edge" back: the graph ablation's arms are defined as unfiltered walks.
    inherits = [n for n, o in configs if o.get("graph") is not None and o["graph"].get("edge_types") is None]
    walkers = [n for n, o in configs if o.get("graph") is not None]
    if walkers and cfg is not None and cfg.get("graph.embedding_provider") and not cfg.get("graph.enabled", True):
        raise RunSetupError(
            f"graph.embedding_provider is set but graph.enabled is false, so {', '.join(walkers)} would be "
            f"seeded by the main embedder, not the graph one: set graph.enabled: true in config.yaml "
            f"for the bench run, or unset graph.embedding_provider")
    configured = getattr(getattr(rag, "graph", None), "edge_types", None)
    if inherits and configured is not None:
        raise RunSetupError(
            f"graph.edge_types is set ({', '.join(sorted(configured))}) and {', '.join(inherits)} would "
            f"inherit it, but those walks are measured unfiltered: set graph.edge_types: null in "
            f"config.yaml for the bench run, or give each walk config its own edge_types")
    # One reranker per distinct spec, shared by the arms that name it; search() never sees the key.
    built = {}
    for name, s in specs.items():
        if s not in built:
            built[s] = _spec_reranker(cfg, name, s)
    rerankers = {name: built[s] for name, s in specs.items()}
    for name, o in configs:
        if name in rerankers:
            _check_spec_arm(rag, name, o, rerankers[name])
    runs = [(name, {k: v for k, v in o.items() if k != "reranker"}) for name, o in configs]
    if rag.hyde.cache is None:
        rag.hyde.cache = HydeCache(cfg.path("retrieval.hyde_cache.path", "data/cache/hyde.sqlite"))
    if llm is not None:
        rag.hyde.llm = rag.generator.llm = llm
        if getattr(rag, "decomposer", None) is not None:
            rag.decomposer.llm = llm
    answer_k = rag.rerank_top_k if answers else None
    index = index_fingerprint(cfg, rag)
    if any(o.get("graph") is not None and o["graph"].get("maps") is not False for _, o in configs):
        index["knowledge_maps"] = knowledge_maps_digest(rag)     # an arm that walks the maps
    meta = {
        "run_id": run_id, "status": "running", "started_at": started.isoformat(timespec="seconds"),
        "git": git, "config_digest": config_digest(cfg), "index": index,
        "questions_digest": _questions_digest(selected), "split": split,
        "suites": [s for s in SUITES if any(q.suite == s for q in selected)],
        "n_questions": len(selected), "limit": limit, "seed": SEED, "interleave": interleave,
        "configs": {name: dict(overrides) for name, overrides in configs},
        "llm": ({"mode": llm.mode, "store": str(llm.store), "model": llm.model}
                if llm is not None else None),
        "answers": {"k": answer_k} if answers else None,
    }

    run_dir = Path(out_root) / run_id
    run_dir.mkdir(parents=True)                     # FileExistsError on a clash: records are never overwritten
    if split in SEALED:
        entry = {"at": _now(), "run_id": run_id, "split": split, "configs": names, "git": git}
        Path(ledger).parent.mkdir(parents=True, exist_ok=True)
        with open(ledger, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    meta["test_ledger_count"] = _ledger_count(Path(ledger))
    _write_json(run_dir / "run.json", meta)

    t_run = time.perf_counter()
    rows_by_config: dict[str, list[dict]] = {name: [] for name in names}
    spent = dict.fromkeys(names, 0.0)               # seconds each configuration's rows took
    try:
        with _quiet_src_logs(quiet_logs), \
                open(run_dir / "per_query.jsonl", "w", encoding="utf-8", newline="\n") as out:

            def run(q, name, overrides):
                t0 = time.perf_counter()
                row = _run_one(rag, q, name, overrides, answer_k=answer_k,
                               strict_llm=llm is not None, reranker=rerankers.get(name))
                rows_by_config[name].append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                spent[name] += time.perf_counter() - t0

            def done(i, name):
                rows = rows_by_config[name]
                errors = sum(1 for r in rows if "error" in r)
                ndcg = [r["metrics"]["ndcg@10"] for r in rows if "metrics" in r]
                mean = f"{sum(ndcg) / len(ndcg):.3f}" if ndcg else "n/a"
                progress(f"[{i}/{len(configs)}] {name}: {len(rows)} questions, {errors} error(s), "
                         f"nDCG@10 {mean}, {spent[name]:.1f}s")

            if warmup:
                _warm_up(rag, runs, rerankers)
            if interleave:
                # A permutation per question, not a fixed rotation: a rotation would keep
                # every arm behind the same neighbour on almost every question, so
                # carryover (a warm cache, a busy core) would not cancel.
                for i, q in enumerate(selected):
                    for name, overrides in random.Random(SEED + i).sample(runs, len(runs)):
                        run(q, name, overrides)
                # ponytail: no progress line until every arm finishes at the end; tail
                # per_query.jsonl (flushed per row) meanwhile, or add a heartbeat if that falls short.
                for i, name in enumerate(names, 1):
                    done(i, name)
            else:
                for i, (name, overrides) in enumerate(runs, 1):
                    for q in selected:
                        run(q, name, overrides)
                    done(i, name)
        summary = summarise(rows_by_config)
        _write_json(run_dir / "summary.json", summary)
        meta.update(status="done", finished_at=_now(),
                    elapsed_s=round(time.perf_counter() - t_run, 1))
        (run_dir / "report.md").write_text(render(summary, meta), encoding="utf-8", newline="\n")
        _write_json(run_dir / "run.json", meta)
    except BaseException as e:
        meta.update(status="failed", error=f"{type(e).__name__}: {e}", finished_at=_now())
        _write_json(run_dir / "run.json", meta)
        raise
    return run_dir
