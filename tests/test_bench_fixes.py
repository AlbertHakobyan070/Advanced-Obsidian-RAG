"""0.38 bench fixes: the judge sees the sources the generator got, judging after a rejection,
twin search of full-size chunks, an unwritable sets folder, a graph embedder the walk does not use,
a bench run without a git checkout."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.generation.generator import Generator
from src.llm.llm_client import LLMResponse
from src.retrieval.retriever import RetrievedDoc

DOCS = [RetrievedDoc(id="a", text="Alpha is the first letter.", metadata={"source_file": "a.md"}),
        RetrievedDoc(id="b", text="Beta was never in the prompt.", metadata={"source_file": "b.md"})]


class _Says:
    provider, model, backend = "openai", "m", "freellmapi"

    def __init__(self, text):
        self.text = text

    def complete(self, system, user, temperature=None, max_tokens=None, **kw):
        return LLMResponse(text=self.text, model=self.model, provider=self.provider)


def _q(status="draft"):
    from eval.bench.questions import question_from_dict
    return question_from_dict({
        "id": "lex-0001", "question": "What is alpha?", "suite": "lexical", "tier": "T1", "split": "dev",
        "answerable": True, "gold": [{"file": "a.md"}], "nuggets": ["first letter"], "expect_course": None,
        "provenance": {"author": "draft", "status": status}}, "t")


def _stamp(monkeypatch):
    for name, value in (("index_fingerprint", {}), ("git_state", {"sha": "abc1234def", "dirty": False}),
                        ("config_digest", "d")):
        monkeypatch.setattr(f"eval.bench.runner.{name}", lambda *a, value=value: dict(value) if isinstance(value, dict) else value)


def _rag(cap=None):
    info = {"timings": {"total": 1.0}, "lanes_run": {}, "cold": False, "hyde_cache": "off",
            "candidates": 2, "reranked": [2]}
    return SimpleNamespace(hyde=SimpleNamespace(cache=object()), rerank_top_k=2,
                           search=lambda q, **kw: (list(DOCS), dict(info)),
                           generator=Generator(_Says("Alpha is first [1].\n\nCONFIDENCE: HIGH"),
                                               max_context_chars=cap))


def test_judge_sees_only_the_sources_the_generator_got(tmp_path, monkeypatch):
    from eval.bench.judge import judge_run
    from eval.bench.runner import run_bench
    from src.llm.replay import ReplayLLM
    _stamp(monkeypatch)
    cap = len(Generator._format_context(DOCS[:1])) + 5                # source 1 fits, source 2 does not
    q = _q()
    run = run_bench(None, [q], [("x", {"lanes": ["dense"]})], rag=_rag(cap), out_root=tmp_path / "runs",
                    ledger=tmp_path / "ledger.jsonl", progress=lambda *_: None, answers=True)
    row = json.loads((run / "per_query.jsonl").read_text(encoding="utf-8").splitlines()[0])["answer"]
    assert (row["k"], row["sources_dropped"]) == (1, 1) and "stop_reason" in row and "usage" in row
    data = tmp_path / "data"
    data.mkdir()
    (data / "chunks.jsonl").write_text(
        "".join(json.dumps({"doc_id": d.id, "text": d.text}) + "\n" for d in DOCS), encoding="utf-8")
    judge_run(run, {q.id: q}, ReplayLLM(tmp_path / "judge.jsonl", mode="record"), data, progress=lambda *_: None)
    (asked,) = [json.loads(line) for line in (tmp_path / "judge.pending.jsonl").read_text(encoding="utf-8").splitlines()]
    assert DOCS[0].text in asked["user"]
    assert DOCS[1].text not in asked["user"]


def test_judging_after_a_question_left_the_sets_names_it(tmp_path, capsys):
    import main
    from eval.bench.questions import save_suite
    sets, data, run = (tmp_path / n for n in ("sets", "data", "run"))
    for d in (sets, data, run):
        d.mkdir()
    save_suite(sets / "lexical.yaml", [_q("rejected")])                    # rejected since the run
    (data / "chunks.jsonl").write_text(json.dumps({"doc_id": "a", "text": "Alpha."}) + "\n", encoding="utf-8")
    (run / "per_query.jsonl").write_text(json.dumps(
        {"qid": "lex-0001", "config": "x", "ids": ["a"], "match": [[0]],
         "answer": {"text": "Alpha [1].", "confidence": "HIGH", "cited": [1], "k": 1}}) + "\n", encoding="utf-8")
    args = main.build_parser().parse_args([
        "bench", "judge", str(run), "--llm", f"record:{tmp_path / 'judge.jsonl'}",
        "--sets", str(sets), "--data-dir", str(data)])
    with pytest.raises(SystemExit) as e:
        args.func(args)
    assert e.value.code == 2
    assert "lex-0001" in capsys.readouterr().err


def test_an_exact_copy_of_a_full_size_chunk_is_found_as_a_twin(tmp_path):
    from test_bench_draft import BISECT, FakeLLM, FakeSearch, drafted, hit, pdf_seed, reply
    text, n = BISECT, 0
    while len(text) < 2950:
        text += f" Remark{n} covers topic{n} briefly."
        n += 1

    def search_hits(payload):                                     # the API's own clipping (serve_api._sources_out)
        cap = payload["include_text"]
        return [hit("copy", text if len(text) <= cap else text[: cap - 1].rstrip() + "…")]

    search = FakeSearch(search_hits, {"copy": {"source_file": "T\\copy.pdf", "page_start": 9, "page_end": 9}})
    run = drafted(tmp_path, "paraphrase", [pdf_seed("p1", text)], FakeLLM(reply()), search)
    (q,) = run.out()
    assert [a.file for a in q.gold[0].alternatives] == ["T\\copy.pdf"]


def test_a_sets_folder_that_cannot_be_written_ends_in_an_error(tmp_path, monkeypatch):
    from eval.bench import questions
    real_open, tries = os.open, []

    class StillSpinning(BaseException):
        pass

    def refuse(path, *a, **kw):
        if not str(path).endswith(questions._LOCK_NAME):
            return real_open(path, *a, **kw)
        tries.append(path)
        if len(tries) > 2000:
            raise StillSpinning
        raise PermissionError(13, "Access is denied", str(path))

    clock = iter(range(10**9))                                    # one second passes per look at the clock
    monkeypatch.setattr(questions, "time", SimpleNamespace(
        monotonic=lambda: next(clock), time=lambda: next(clock), sleep=lambda s: None))
    monkeypatch.setattr(questions.os, "open", refuse)
    with pytest.raises(TimeoutError, match="cannot be written"):
        with questions.sets_lock(tmp_path):
            pass


def test_a_graph_embedder_the_walk_would_not_use_is_refused(tmp_path, monkeypatch):
    from eval.bench.runner import RunSetupError, run_bench
    from src.utils.config_loader import Config
    _stamp(monkeypatch)
    walk = [("w", {"graph": {"walk": "x"}})]
    cfg = Config({"graph": {"embedding_provider": "p", "enabled": False}}, Path("."))
    with pytest.raises(RunSetupError, match="graph.embedding_provider.*graph.enabled"):
        run_bench(cfg, [_q()], walk, rag=_rag(), out_root=tmp_path / "runs",
                  ledger=tmp_path / "l.jsonl", progress=lambda *_: None)
    assert not (tmp_path / "runs").exists()


def test_a_run_without_a_git_checkout_says_so(tmp_path, monkeypatch):
    from eval.bench.runner import RunSetupError, run_bench

    def no_git(repo):
        raise RuntimeError("git rev-parse HEAD failed (exit 128): not a git repository")
    monkeypatch.setattr("eval.bench.runner.git_state", no_git)
    with pytest.raises(RunSetupError, match="git checkout"):
        run_bench(None, [_q()], [("x", {"lanes": ["dense"]})], rag=_rag(), out_root=tmp_path / "runs",
                  ledger=tmp_path / "l.jsonl", progress=lambda *_: None)


def test_the_canvas_only_arm_does_not_walk_knowledge_maps(tmp_path):
    from eval.bench.configs import graph_ablation
    from test_graph_search import _rag
    from test_km_walk import _expander, _write_map
    expander, staging, _ = _expander(tmp_path)
    expander.seed_from_query = lambda *a, **kw: []           # no canvas chunk matches this question
    _write_map(staging)
    rag = _rag(expander)
    arms = dict(graph_ablation())
    _, info = rag.graph_search("capital", graph=dict(arms["G-legacy"]["graph"]), top_k=3)
    assert info["graph"]["added_ids"] == []
    _, info = rag.graph_search("capital", graph=dict(arms["G-e1e4"]["graph"]), top_k=3)
    assert info["graph"]["added_ids"] != []                   # the later arm keeps the maps


def test_the_index_fingerprint_digests_the_staged_maps_when_an_arm_walks(tmp_path, monkeypatch):
    from eval.bench.fingerprint import knowledge_maps_digest
    from test_km_walk import _expander, _write_map
    expander, staging, _ = _expander(tmp_path)
    rag = SimpleNamespace(graph=expander)
    assert knowledge_maps_digest(rag) is None
    d = _write_map(staging)
    first = knowledge_maps_digest(rag)
    assert first and knowledge_maps_digest(rag) == first
    (d / "map.json").write_text((d / "map.json").read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert knowledge_maps_digest(rag) != first
    from eval.bench.runner import run_bench
    _stamp(monkeypatch)
    for n, (arms, expect) in enumerate((([("w", {"graph": {"maps": False}})], False), ([("w", {"graph": {}})], True),
                                        ([("x", {"lanes": ["dense"]})], False))):
        run = run_bench(None, [_q()], arms, rag=_rag_with(expander), out_root=tmp_path / f"r{n}",
                        ledger=tmp_path / "l.jsonl", progress=lambda *_: None)
        assert ("knowledge_maps" in json.loads((run / "run.json").read_text(encoding="utf-8"))["index"]) is expect


def _rag_with(graph):
    r = _rag()
    r.graph = graph
    r.graph_search = lambda q, graph=None, **kw: _gs(r, q, graph, kw)
    return r


def _gs(r, q, graph, kw):
    docs, info = r.search(q, **kw)
    info["graph"] = {"walk": graph is not None, "added_ids": [], "seed_ids": [], "search_metas": [], "provenance": [],
                     "stats": None, "paths": []}
    return docs, info


def test_the_map_digest_covers_the_maps_the_walk_reads(tmp_path, monkeypatch):
    from eval.bench.fingerprint import knowledge_maps_digest
    rag = SimpleNamespace(graph=SimpleNamespace(km_staging=tmp_path, knowledge_maps=True))
    for rel in ("book/chapter", "book/locked"):
        (tmp_path / rel).mkdir(parents=True)
        (tmp_path / rel / "map.json").write_text("{}", encoding="utf-8")
    read = Path.read_bytes
    def refuse(self):
        if "locked" in self.parts:
            raise PermissionError(13, "denied")
        return read(self)
    monkeypatch.setattr(Path, "read_bytes", refuse)
    before = knowledge_maps_digest(rag)                      # the walk goes on without the locked one
    (tmp_path / "backup").mkdir()
    (tmp_path / "backup" / "map.json").write_text("[]", encoding="utf-8")
    assert before and knowledge_maps_digest(rag) == before   # no walk reads staging/backup/map.json


def test_a_walk_option_left_null_counts_as_its_default(tmp_path, monkeypatch):
    from eval.bench import runner
    from src.utils.config_loader import Config
    _stamp(monkeypatch)
    monkeypatch.setattr(runner, "knowledge_maps_digest", lambda rag: "maps")
    cfg = Config({"graph": {"embedding_provider": "p"}}, Path("."))              # graph.enabled left out: on, as GraphExpander reads it
    run = runner.run_bench(cfg, [_q()], [("x", {"graph": {"maps": None}})], rag=_rag_with(None), out_root=tmp_path / "runs",
                           ledger=tmp_path / "ledger.jsonl", progress=lambda *_: None)
    assert json.loads((run / "run.json").read_text(encoding="utf-8"))["index"]["knowledge_maps"] == "maps"
