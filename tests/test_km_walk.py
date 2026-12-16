"""Graph walk over a staged knowledge map (src/knowledge_map/walk.py + GraphExpander.walk_maps).

A map stays out of the index: the walk reads map.json from knowledge_map.staging_dir,
seeds from its nodes by the dense embedder alone, follows its non-structural edges, and
bridges every reached node to the PDF's own indexed page chunks. Offline: WhereCollection
(tests/test_graph_engine.py) refuses any filter real Chroma would, and $lte/$gte are
counted so a page range never reaches the store.
"""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.knowledge_map.walk import KM_PREFIX, load_maps, node_pages, parse_node_id
from src.retrieval.graph_expand import GraphExpander
from test_graph_engine import FakeRetriever, WhereCollection

# ---- a two-node-plus-hub map of a PDF ----

LAW = "Laws/CBA Law.pdf"
VOCAB = ("capital", "standards", "licence", "sanction", "liquidity")


def _node(nid, kind, title, summary, pages, section="sec-1"):
    return {"id": nid, "kind": kind, "title": title, "summary": summary, "section": section,
            "importance": 2, "quotes": [{"text": f"quote of {nid}", "pages": [p]} for p in pages],
            "source_pages": [[min(pages), max(pages)]] if pages else []}


def _edge(eid, s, t, typ, status="stated"):
    return {"id": eid, "source": s, "target": t, "type": typ, "status": status, "quote": None}


MAP = {
    "version": 1, "source": {"file": LAW, "sha256": "ab", "pages": [1, 9], "title": "CBA Law"},
    "chapter": {"title": "Pages 1-9", "template": "statute"},
    "nodes": [
        {"id": "chapter", "kind": "hub", "title": "CBA Law", "summary": "", "quotes": [],
         "source_pages": [[1, 9]]},
        {"id": "sec-1", "kind": "hub", "title": "Chapter 1", "summary": "", "quotes": [],
         "source_pages": [[1, 9]]},
        _node("p-capital", "provision", "Art. 19 Capital standards",
              "The Central Bank sets capital standards for banks", [4]),
        _node("p-liquidity", "provision", "Art. 20 Liquidity standards",
              "Liquidity standards banks must keep", [5, 6]),
        _node("s-sanction", "sanction", "Art. 60 Sanction",
              "A sanction for breaching the standards", [8]),
        _node("p-licence", "provision", "Art. 5 Licence", "A bank needs a licence", [2]),
    ],
    "edges": [
        _edge("e1", "p-capital", "p-liquidity", "refers-to"),
        _edge("e2", "s-sanction", "p-capital", "consequence-of", "inferred"),
        _edge("e3", "p-licence", "sec-1", "part-of", "structural"),
        _edge("e4", "p-capital", "sec-1", "part-of", "structural"),
    ],
}


def _write_map(staging: Path, rel="cba-law/pages-1-9", data=MAP) -> Path:
    d = staging / rel
    d.mkdir(parents=True)
    (d / "map.json").write_text(json.dumps(data), encoding="utf-8")
    return d


class BagEmbedder:
    """A dense stand-in: one dimension per VOCAB word; the Armenian word for standards
    lands on 'standards', so a query with no Latin token still seeds (the BM25 lane is
    Latin-only and is never asked)."""
    def __init__(self):
        self.doc_calls = 0

    def _vec(self, text):
        t = text.casefold().replace("նորմատիվ", "standards")
        return [float(t.count(w)) for w in VOCAB]

    def embed_documents(self, texts):
        self.doc_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class NoSparseRetriever(FakeRetriever):
    route_pointers = None                    # as on HybridRetriever with no route sidecar

    def _dense_search(self, qvec, top_k, where=None):
        """The dense lane over the store's rows, ranked by the BagEmbedder (where checked
        like Chroma's): how map seeding finds the mapped PDF's own best pages."""
        from test_graph_engine import _match
        rows = [(i, t, m) for i, (t, m) in self.collection.rows.items() if _match(m, where)]
        score = lambda r: sum(a * b for a, b in zip(self.embedder._vec(r[1]), qvec))
        # a bag of words has no notion of "near": only pages sharing a word are hits
        return sorted((r for r in rows if score(r) > 0), key=lambda r: (-score(r), r[0]))[:top_k]
    def _get_bm25(self):
        raise AssertionError("map seeding must not use the sparse lane")


PAGE_TEXT = {2: "licence", 4: "capital standards", 5: "liquidity", 6: "liquidity", 8: "sanction"}


def _law_rows():
    rows = {}
    for p in range(1, 10):
        rows[f"law-p{p}"] = (f"page {p} {PAGE_TEXT.get(p, '')}", {"source_file": "Laws\\CBA Law.pdf", "file_type": "pdf",
                                                "page_start": p, "page_end": p, "provenance": "source"})
    rows["other-pdf"] = ("x", {"source_file": "Other.pdf", "file_type": "pdf", "page_start": 4, "page_end": 4})
    return rows


def _expander(tmp_path, rows=None, **kw):
    staging = tmp_path / "staging"
    staging.mkdir(exist_ok=True)
    store = WhereCollection(dict(_law_rows() if rows is None else rows))
    retr = NoSparseRetriever(store)
    retr.embedder = BagEmbedder()
    g = GraphExpander(retr, knowledge_maps=True, km_staging=staging, **kw)
    return g, staging, store


# ---- loading ----

def test_load_maps_keeps_nodes_and_drops_structural_edges(tmp_path):
    _write_map(tmp_path)
    (m,) = load_maps(tmp_path)
    assert m.rel == "cba-law/pages-1-9" and m.source_file == LAW
    assert {e["id"] for e in m.edges} == {"e1", "e2"}
    assert "p-capital" in m.nodes and m.nodes["sec-1"]["kind"] == "hub"
    assert load_maps(tmp_path / "missing") == []


def test_node_pages_follow_quotes_in_order_then_source_pages():
    assert node_pages(_node("x", "provision", "t", "s", [6, 5, 6])) == [6, 5]
    assert node_pages({"quotes": [], "source_pages": [[3, 4]]}) == [3, 4]


def test_node_ids_round_trip():
    nid = f"{KM_PREFIX}cba-law/pages-1-9#p-capital"
    assert parse_node_id(nid) == ("cba-law/pages-1-9", "p-capital")
    assert parse_node_id("law-p4") is None


# ---- a map.json that cannot be read ----

def _break_map(staging, how, monkeypatch) -> str:
    """Stage a second map, broken one way; returns its rel."""
    rel = "broken/ch-1"
    if how == "missing":
        # Listed by the glob, gone before it is read: a map folder deleted mid-walk.
        real, gone = Path.glob, staging / rel / "map.json"
        monkeypatch.setattr(Path, "glob", lambda self, pat, **kw: (
            [*real(self, pat, **kw), gone] if self == staging else real(self, pat, **kw)))
        return rel
    data = json.loads(json.dumps(MAP))
    if how == "node_without_id":
        del data["nodes"][2]["id"]
    elif how == "page_not_a_number":
        data["nodes"][2]["quotes"][0]["pages"] = ["four"]
    d = _write_map(staging, rel=rel, data=data)
    if how == "json":                                        # review K2: a truncated write
        (d / "map.json").write_text('{"version": 1, "nodes": [', encoding="utf-8")
    return rel


@pytest.mark.parametrize("how", ["json", "node_without_id", "page_not_a_number", "missing"])
def test_a_map_that_cannot_be_read_is_skipped_named_and_the_rest_walks(tmp_path, monkeypatch, caplog, how):
    """One bad map.json used to take graph mode down: load_maps ran on every walk, before
    the seeds were looked at, so a JSONDecodeError became POST /graph/expand's 400 for an
    unknown map node id even with chunk-only seeds, and the canvas walk never ran. Now the
    map is left out, logged and named, and the good map and the canvas lane still walk."""
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    rel = _break_map(staging, how, monkeypatch)
    with caplog.at_level("WARNING", logger="src.knowledge_map.walk"):
        res = g.walk_maps(query="capital", seed_top_k=1, depth=0)
    assert [n["map"] for n in res["nodes"] if n["kind"] == "map"] == ["cba-law/pages-1-9"]
    (skip,) = res["stats"]["maps_skipped"]
    assert skip["map"] == rel and skip["reason"] and rel in res["note"]
    assert any(str(staging / rel / "map.json") in r.getMessage() for r in caplog.records)
    api = _route(monkeypatch, g)
    out = api.graph_expand(api.GraphExpandIn(seeds=["law-p4"], depth=0))   # chunk-only seeds
    assert "error" not in out and out["seed_ids"] == ["law-p4"]


def test_with_every_map_skipped_the_walk_names_them_rather_than_none_staged(tmp_path):
    """Review K2's lone truncated map: the walk answers, empty, and names it. None would
    read as "no knowledge map is staged" on POST /graph/expand, and a km: seed into the
    broken map would be dropped without a word."""
    g, staging, _ = _expander(tmp_path)
    (_write_map(staging, rel="broken/ch-1") / "map.json").write_text('{"version": 1, "nodes": [', encoding="utf-8")
    res = g.walk_maps(query="capital", depth=0)
    assert res["nodes"] == [] and [s["map"] for s in res["stats"]["maps_skipped"]] == ["broken/ch-1"]
    assert "broken/ch-1" in res["note"]


def test_an_unknown_map_node_id_raises_its_own_error(tmp_path):
    """A ValueError, so serve_api's existing 400 still names it; a node of a map that was
    skipped is unknown too, and the error says why."""
    from src.knowledge_map.walk import UnknownMapNodeError
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    (_write_map(staging, rel="broken/ch-1") / "map.json").write_text("{", encoding="utf-8")
    assert issubclass(UnknownMapNodeError, ValueError)
    with pytest.raises(UnknownMapNodeError, match="nope"):
        g.walk_maps(seed_ids=[f"{KM_PREFIX}cba-law/pages-1-9#nope"])
    with pytest.raises(UnknownMapNodeError, match="broken/ch-1.*JSONDecodeError"):
        g.walk_maps(seed_ids=[f"{KM_PREFIX}broken/ch-1#p-capital"])


# ---- seeding ----

def test_seeds_rank_concept_nodes_by_the_dense_embedder_only(tmp_path):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    res = g.walk_maps(query="capital standards", seed_top_k=1, depth=0)
    (seed,) = [n for n in res["nodes"] if n["kind"] == "map"]
    assert seed["id"] == f"{KM_PREFIX}cba-law/pages-1-9#p-capital" and seed["depth"] == 0
    assert seed["provenance"] == "generated" and seed["label"] == "Art. 19 Capital standards"


def test_seeds_come_from_the_pdfs_own_best_pages_first(tmp_path):
    """Measured on the CBA law with EG2: Armenian questions against the map's short English
    titles hit 5/20 expected articles, against the law's own page chunks 13/20. So the
    mapped PDF's best pages lead, and node similarity orders the rest."""
    rows = _law_rows()
    rows["law-p5"] = ("page 5 sanction sanction for liquidity breaches", rows["law-p5"][1])
    g, staging, store = _expander(tmp_path, rows=rows)
    _write_map(staging)
    res = g.walk_maps(query="sanction", seed_top_k=2, depth=0)
    # page 5 (two hits) outranks page 8: the liquidity node on it leads, though its own
    # title never says "sanction"; by node similarity alone the sanction node would lead
    assert [n["canvas_node_id"] for n in res["nodes"] if n["kind"] == "map"] == ["p-liquidity", "s-sanction"]
    dense = [json.dumps(c["where"]) for c in store.calls if c["where"]]
    assert dense and not any("$lte" in w or "$gte" in w for w in dense)


def _stats_map(title="Variance", summary="Spread of a sample around its mean"):
    return {"version": 1, "source": {"file": "Stats/Book.pdf", "sha256": "cd", "pages": [1, 5], "title": "Stats"},
            "nodes": [_node("c-variance", "concept", title, summary, [3])], "edges": []}


def _with_stats_page(rows, text):
    rows["stats-p3"] = (text, {"source_file": "Stats\\Book.pdf", "file_type": "pdf",
                               "page_start": 3, "page_end": 3, "provenance": "source"})
    return rows


def test_seed_ranks_are_one_ranking_across_maps(tmp_path):
    """Review K1. Each map's pages were ranked by a search of its own PDF, then every map's
    nodes sorted together on that rank: the best page of an unrelated book tied the law's
    best page, and Chroma's query has no distance cutoff, so every staged map always had
    one. Now ONE search over every mapped PDF ranks the pages: the law's second page beats
    the statistics book's best, so both seeds come from the law."""
    rows = _with_stats_page(_law_rows(), "page 3 reporting standards")
    rows["law-p5"] = ("page 5 liquidity standards, capital buffers", rows["law-p5"][1])
    g, staging, _ = _expander(tmp_path, rows=rows)
    _write_map(staging)
    _write_map(staging, rel="stats/ch-1", data=_stats_map())
    wheres, dense = [], g.retriever._dense_search
    g.retriever._dense_search = lambda q, k, where=None: wheres.append(where) or dense(q, k, where)
    res = g.walk_maps(query="capital standards", seed_top_k=2, depth=0)
    seeds = [(n["map"], n["canvas_node_id"]) for n in res["nodes"] if n["kind"] == "map"]
    assert seeds == [("cba-law/pages-1-9", "p-capital"), ("cba-law/pages-1-9", "p-liquidity")]
    (where,) = wheres                                         # one dense query for two maps
    assert {"Laws\\CBA Law.pdf", "Stats\\Book.pdf"} <= set(where["source_file"]["$in"])


def test_a_map_whose_pdf_has_no_page_in_the_hits_seeds_nothing(tmp_path):
    """The statistics node is titled 'Capital standards' too, but no page of its book is
    among the hits, so the law's own nodes take both slots. (Before, its empty page ranking
    put every node of it ahead of the law's nodes on unhit pages.)"""
    g, staging, _ = _expander(tmp_path, rows=_with_stats_page(_law_rows(), "page 3 variance"))
    _write_map(staging)
    _write_map(staging, rel="stats/ch-1", data=_stats_map("Capital standards", "for statisticians"))
    res = g.walk_maps(query="capital standards", seed_top_k=2, depth=0)
    assert [n["canvas_node_id"] for n in res["nodes"] if n["kind"] == "map"] == ["p-capital", "p-liquidity"]


def test_a_map_with_no_node_to_seed_takes_no_part_in_the_page_search(tmp_path):
    """A map of hubs only seeds nothing, so its PDF is not searched: its pages would fill
    the one hit list and leave every other map without a seed."""
    rows = _law_rows()
    for p in range(1, 7):
        rows[f"hubs-p{p}"] = ("capital standards " * 3, {"source_file": "Hubs\\Book.pdf", "file_type": "pdf",
                                                         "page_start": p, "page_end": p})
    g, staging, _ = _expander(tmp_path, rows=rows)
    _write_map(staging)
    _write_map(staging, rel="hubs/ch-1", data={"version": 1, "source": {"file": "Hubs/Book.pdf", "title": "Hubs"},
                                               "nodes": [MAP["nodes"][0]], "edges": []})
    res = g.walk_maps(query="capital standards", seed_top_k=1, depth=0)
    assert [n["canvas_node_id"] for n in res["nodes"] if n["kind"] == "map"] == ["p-capital"]


def test_a_zero_cosine_seed_reads_0_not_none(tmp_path):
    """A seed on a hit page whose title and summary share nothing with the question has a
    cosine of 0.0, and says so: None is for nodes that were never scored (walked ones)."""
    g, staging, _ = _expander(tmp_path, rows=_with_stats_page(_law_rows(), "page 3 reporting standards"))
    _write_map(staging, rel="stats/ch-1", data=_stats_map())
    res = g.walk_maps(query="standards", seed_top_k=1, depth=0)
    (seed,) = [n for n in res["nodes"] if n["kind"] == "map"]
    assert seed["canvas_node_id"] == "c-variance" and seed["score"] == 0.0


def test_an_armenian_query_seeds_through_the_dense_lane(tmp_path):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    res = g.walk_maps(query="Որոնք են ԿԲ նորմատիվ", seed_top_k=2, depth=0)
    seeds = {n["canvas_node_id"] for n in res["nodes"] if n["kind"] == "map"}
    assert seeds and seeds <= {"p-capital", "p-liquidity", "s-sanction"}
    assert not seeds & {"chapter", "sec-1"}                   # hubs never seed


def test_node_vectors_are_cached_until_the_map_changes(tmp_path):
    g, staging, _ = _expander(tmp_path)
    d = _write_map(staging)
    g.walk_maps(query="capital", depth=0)
    g.walk_maps(query="liquidity", depth=0)
    assert g.retriever.embedder.doc_calls == 1
    data = json.loads((d / "map.json").read_text(encoding="utf-8"))
    data["nodes"][2]["summary"] += " (amended)"
    (d / "map.json").write_text(json.dumps(data) + " ", encoding="utf-8")
    g.walk_maps(query="capital", depth=0)
    assert g.retriever.embedder.doc_calls == 2


def test_a_removed_map_is_not_walked(tmp_path):
    import shutil
    g, staging, _ = _expander(tmp_path)
    d = _write_map(staging)
    assert g.walk_maps(query="capital", depth=0)["nodes"]
    shutil.rmtree(d)
    assert g.walk_maps(query="capital", depth=0) is None


def test_off_or_no_staging_means_no_map_walk(tmp_path):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    g.knowledge_maps = False
    assert g.walk_maps(query="capital") is None
    g.knowledge_maps, g.km_staging = True, None
    assert g.walk_maps(query="capital") is None


# ---- the walk ----

def test_walk_follows_semantic_edges_both_ways_never_part_of(tmp_path):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    res = g.walk_maps(query="capital", seed_top_k=1, depth=2)
    maps = {n["canvas_node_id"]: n for n in res["nodes"] if n["kind"] == "map"}
    assert set(maps) == {"p-capital", "p-liquidity", "s-sanction"}       # never the licence or a hub
    hops = {(t["parent"].split("#")[1], t["child"].split("#")[1], t["label"], t["direction"])
            for t in res["tree"] if t["kind"] == "map"}
    assert hops == {("p-capital", "p-liquidity", "refers-to", "->"),
                    ("p-capital", "s-sanction", "consequence-of", "<-")}
    assert res["stats"]["map_seeds"] == 1 and res["paths"]


def test_direction_and_edge_types_filter_map_edges(tmp_path):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    down = g.walk_maps(query="capital", seed_top_k=1, depth=2, direction="down")
    assert {n["canvas_node_id"] for n in down["nodes"] if n["kind"] == "map"} == {"p-capital", "p-liquidity"}
    typed = g.walk_maps(query="capital", seed_top_k=1, depth=2, edge_types=["consequence-of"])
    assert {n["canvas_node_id"] for n in typed["nodes"] if n["kind"] == "map"} == {"p-capital", "s-sanction"}
    assert typed["stats"]["filtered_edges"] == 1


def test_max_total_caps_map_nodes_and_says_so(tmp_path):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    res = g.walk_maps(query="capital", seed_top_k=1, depth=2, max_total=2)
    assert len([n for n in res["nodes"] if n["kind"] == "map"]) == 2
    assert "max_total" in res["stats"]["caps_hit"]


def test_seeding_by_map_node_id(tmp_path):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    sid = f"{KM_PREFIX}cba-law/pages-1-9#s-sanction"
    res = g.walk_maps(seed_ids=[sid], depth=1)
    assert {n["canvas_node_id"] for n in res["nodes"] if n["kind"] == "map"} == {"s-sanction", "p-capital"}
    with pytest.raises(ValueError, match="unknown"):
        g.walk_maps(seed_ids=[f"{KM_PREFIX}cba-law/pages-1-9#nope"])


# ---- bridges to the PDF's own chunks ----

def test_bridges_take_the_quote_pages_with_an_in_filter_only(tmp_path):
    g, staging, store = _expander(tmp_path)
    _write_map(staging)
    res = g.walk_maps(query="liquidity", seed_top_k=1, depth=0)
    bridges = [n for n in res["nodes"] if n["kind"] == "bridge"]
    assert [b["id"] for b in bridges] == ["law-p5", "law-p6"]                # quote pages, in order
    assert all(t["kind"] == "bridge" and t["label"] in ("p. 5", "p. 6") for t in res["tree"] if t["kind"] == "bridge")
    wheres = [json.dumps(c["where"]) for c in store.calls if c["where"]]
    assert wheres and not any("$lte" in w or "$gte" in w for w in wheres)
    assert len(wheres) == 1                                                   # one fetch per source file


def test_bridges_respect_target_max_chunks_and_bridge_max_total(tmp_path):
    g, staging, _ = _expander(tmp_path, target_max_chunks=1, bridge_max_total=2)
    _write_map(staging)
    res = g.walk_maps(query="capital", seed_top_k=1, depth=2)
    bridges = [n for n in res["nodes"] if n["kind"] == "bridge"]
    assert len(bridges) == 2 and "bridge_max_total" in res["stats"]["caps_hit"]
    parents = [t["parent"] for t in res["tree"] if t["kind"] == "bridge"]
    assert len(parents) == len(set(parents))                                 # one chunk per node


def test_a_map_whose_pdf_is_not_indexed_still_walks_and_says_why(tmp_path):
    g, staging, _ = _expander(tmp_path, rows={})
    _write_map(staging)
    res = g.walk_maps(query="capital", seed_top_k=1, depth=1)
    assert [n for n in res["nodes"] if n["kind"] == "map"]
    assert not [n for n in res["nodes"] if n["kind"] == "bridge"]
    assert res["stats"]["map_pdf_not_indexed"] == [LAW]
    assert "not in the index" in res["note"]


# ---- merging into a canvas walk ----

def test_with_maps_merges_into_the_expand_contract(tmp_path):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    canvas = g.expand([])
    out = g.with_maps(canvas, query="capital", seed_top_k=1, depth=1)
    assert out["stats"]["seeds"] == 1 and out["stats"]["map_walk"]["map_seeds"] == 1
    assert {n["kind"] for n in out["nodes"]} == {"map", "bridge"}
    assert out["paths"] and out["tree"]
    g.knowledge_maps = False
    assert g.with_maps(canvas, query="capital") is canvas


def test_map_nodes_carry_their_bridges_as_routed_ids(tmp_path):
    """The console's graph answer sends a ticked generated node's routed_ids in its place:
    a map node's are its own bridged PDF chunks, so /answer cites the law, never the map."""
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    res = g.walk_maps(query="liquidity", seed_top_k=1, depth=0)
    (node,) = [n for n in res["nodes"] if n["kind"] == "map"]
    assert node["routed_ids"] == ["law-p5", "law-p6"]
    g.attach_routed_ids(res["nodes"])                       # no sidecar: a no-op either way
    g.retriever.route_pointers = object()
    g.retriever.routed_for = lambda *a: pytest.fail("a map node is never routed by the sidecar")
    g.attach_routed_ids([node])
    assert node["routed_ids"] == ["law-p5", "law-p6"]


def test_with_maps_totals_the_stats_the_console_shows(tmp_path):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    out = g.with_maps(g.expand([]), query="capital", seed_top_k=1, depth=1)
    mw = out["stats"]["map_walk"]
    assert out["stats"]["seeds"] == 1 and out["stats"]["nodes"] == mw["nodes"] == 3
    assert out["stats"]["edges"] == mw["edges"] == 2
    assert g.with_maps(g.expand([]), query=None) is not None                 # nothing to seed: unchanged
    assert "map_walk" not in g.with_maps(g.expand([]), query=None)["stats"]


# ---- POST /graph/expand ----

def _route(monkeypatch, g):
    import serve_api
    from types import SimpleNamespace
    monkeypatch.setitem(serve_api._STATE, "rag", SimpleNamespace(graph=g, retriever=g.retriever))
    g.seed_from_query = lambda *a, **k: []                  # the canvas lane holds nothing here
    return serve_api


def test_route_walks_the_map_when_no_canvas_chunk_matches(tmp_path, monkeypatch):
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    api = _route(monkeypatch, g)
    out = api.graph_expand(api.GraphExpandIn(q="capital", seed_top_k=1, depth=1))
    assert "error" not in out and "note" not in out
    seed = f"{KM_PREFIX}cba-law/pages-1-9#p-capital"
    assert out["seed_ids"] == [seed] and out["stats"]["nodes"] == 3
    assert {n["kind"] for n in out["nodes"]} == {"map", "bridge"}


def test_route_with_nothing_to_walk_names_both_lanes(tmp_path, monkeypatch):
    g, _, _ = _expander(tmp_path)                         # staging is empty
    api = _route(monkeypatch, g)
    out = api.graph_expand(api.GraphExpandIn(q="capital"))
    assert out["nodes"] == [] and "no canvas chunks matched" in out["note"]
    assert "no knowledge map is staged" in out["note"]


def test_route_seeds_from_a_map_node_id_and_names_an_unknown_one(tmp_path, monkeypatch):
    from fastapi import HTTPException
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    api = _route(monkeypatch, g)
    sid = f"{KM_PREFIX}cba-law/pages-1-9#s-sanction"
    out = api.graph_expand(api.GraphExpandIn(seeds=[sid], depth=1))
    assert out["seed_ids"] == [sid] and out["seeded_by"] == "ids"
    with pytest.raises(HTTPException) as exc_info:
        api.graph_expand(api.GraphExpandIn(seeds=[f"{KM_PREFIX}cba-law/pages-1-9#nope"]))
    assert exc_info.value.status_code == 400 and "nope" in str(exc_info.value.detail)


def test_route_reports_a_server_side_walk_error_as_a_failure_not_a_bad_request(tmp_path, monkeypatch):
    """Only an unknown km: id is the caller's fault (a 400). Any other ValueError from
    the walk (numpy, the embedder, Chroma, a page that will not convert) is the server's,
    and reads as a failed walk, never as a bad request."""
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    api = _route(monkeypatch, g)

    def broken(*a, **k):
        raise ValueError("could not convert string to float: 'x'")
    g.walk_maps = broken
    out = api.graph_expand(api.GraphExpandIn(q="capital"))
    assert out["error"].startswith("Knowledge-map walk failed (ValueError: could not convert")


def test_route_with_every_map_skipped_and_no_canvas_hit_names_the_skipped_maps(tmp_path, monkeypatch):
    """The early "nothing to walk" answer used to build its own note and drop the
    walk's, so a vault whose only map was unreadable just read "no canvas chunks
    matched", with no word of the map."""
    g, staging, _ = _expander(tmp_path)
    (_write_map(staging, rel="broken/ch-1") / "map.json").write_text('{"version": 1, "nodes": [', encoding="utf-8")
    api = _route(monkeypatch, g)
    out = api.graph_expand(api.GraphExpandIn(q="capital"))
    assert out["nodes"] == [] and "no canvas chunks matched" in out["note"]
    assert "broken/ch-1" in out["note"] and "no knowledge map is staged" not in out["note"]


def test_route_keeps_the_map_note_beside_the_unlabelled_edges_note(tmp_path, monkeypatch):
    """The unlabelled-edges warning assigned result["note"], erasing the map walk's note
    (a skipped map, an unindexed PDF) that merge_walks had put there. Both stay."""
    g, staging, _ = _expander(tmp_path)
    _write_map(staging)
    (_write_map(staging, rel="broken/ch-1") / "map.json").write_text('{"version": 1, "nodes": [', encoding="utf-8")
    api = _route(monkeypatch, g)
    real = g.expand

    def unlabelled(*a, **k):
        r = real(*a, **k)
        r["stats"]["edges_labelled"] = False
        return r
    g.expand = unlabelled
    out = api.graph_expand(api.GraphExpandIn(q="capital", seed_top_k=1, depth=1))
    assert "UNLABELLED" in out["note"] and "broken/ch-1" in out["note"]


# ---- RAGPipeline.graph_search (POST /evidence_pack graph:true) ----

def test_graph_search_reranks_bridged_pdf_chunks_never_map_nodes(tmp_path):
    from test_graph_search import _Graph, _rag
    from src.retrieval.retriever import RetrievedDoc

    class MapGraph(_Graph):
        def with_maps(self, result, query=None, **kw):
            self.map_calls = kw
            return {**result,
                    "nodes": [*result["nodes"], {"id": "km:m/c#p-capital", "depth": 0, "kind": "map"},
                              {"id": "law-p4", "depth": 1, "kind": "bridge"}],
                    "tree": [*result["tree"], {"parent": "km:m/c#p-capital", "child": "law-p4",
                                               "label": "p. 4", "direction": "->", "depth": 1,
                                               "kind": "bridge"}],
                    "stats": {**result["stats"], "map_walk": {"map_seeds": 1}}}

        def _fetch_ids(self, ids):
            assert not any(i.startswith(KM_PREFIX) for i in ids), ids
            return [RetrievedDoc(i, f"page {i}", {"file_type": "pdf"}) for i in ids]

    rag = _rag(MapGraph())
    docs, info = rag.graph_search("q", graph={"depth": 1, "seed_top_k": 3}, top_k=3)
    (call,) = rag.reranker.calls
    assert "law-p4" in call["ids"] and not any(i.startswith(KM_PREFIX) for i in call["ids"])
    assert rag.graph.map_calls == {"depth": 1, "seed_top_k": 3}
    assert info["graph"]["map_seeds"] == 1 and info["graph"]["added_ids"] == ["law-p4"]
    assert "note" not in info["graph"]


def test_graph_search_with_nothing_to_walk_says_why():
    from test_graph_search import _rag, _search_docs
    rag = _rag()
    rag.search = lambda q, **kw: ([d for d in _search_docs() if d.metadata["file_type"] != "canvas"],
                                  {"rerank_top_k": 3, "rerank_mode": "cross_encoder",
                                   "rerank_instruction": "", "timings": {"total": 1.0}})
    docs, info = rag.graph_search("q", graph={}, top_k=3)
    assert info["graph"]["seeds"] == 0 and info["graph"]["map_seeds"] == 0
    assert "no canvas chunk matched" in info["graph"]["note"]
