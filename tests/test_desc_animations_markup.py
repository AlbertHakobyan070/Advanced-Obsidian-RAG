"""Description-mode animations for chunking, the graph walk and fusion (0.37.0)."""
import re
from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "webui" / "index.html").read_text(encoding="utf-8")
KEYS = ("parser.chunking", "parser.max_chunk_size", "parser.overlap_size", "graph.max_depth",
        "graph.max_per_hop", "graph.max_total", "graph.bridges", "retrieval.lane_weights",
        "retrieval.rerank_pool", "retrieval.rerank_top_k")


def _section(tab: str) -> str:
    a = HTML.index(f'<section id="tab-{tab}">')
    return HTML[a:HTML.index("</section>", a)]


def _ingest_page(page: str) -> str:
    ing = _section("ingest")
    a = ing.index(f'data-ipage-panel="{page}"')
    nxt = [ing.find(f'data-ipage-panel="{p}"', a + 1) for p in ("add", "graph", "advanced", "vault")]
    nxt = [n for n in nxt if n > a]
    return ing[a:min(nxt) if nxt else len(ing)]


def _fn(name: str) -> str:
    a = HTML.index(f"function {name}(")
    return HTML[a:HTML.index("\n}", a)]


def _anims(chunk: str) -> list[str]:
    return re.findall(r'<figure class="desc-anim" data-anim="(\w+)"', chunk)


def test_each_picture_sits_beside_the_setting_it_explains():
    assert _anims(_ingest_page("add")) == ["chunking"]
    adv = _ingest_page("advanced")
    chunking_group = adv[adv.index('data-group="chunking"'):]
    assert _anims(chunking_group[:chunking_group.index("</fieldset>")]) == ["chunking"]
    assert _anims(_ingest_page("graph")) == ["graphwalk"]
    query = _section("query")
    graph_panel = query[query.index('id="q-graph-panel"'):]
    assert "graphwalk" in _anims(graph_panel)
    ranking = query[query.index("Ranking &amp; context"):]
    assert _anims(ranking)[0] == "fusion"


def test_they_show_only_in_description_mode_and_respect_reduced_motion():
    assert ".desc-anim{display:none}" in HTML
    assert "body.descs .desc-anim{display:block}" in HTML
    m = re.search(r"@media \(prefers-reduced-motion: reduce\)\{([^}]*\{[^}]*\})", HTML[HTML.index(".desc-anim{"):])
    assert m and ".desc-anim" in m.group(1) and "animation:none" in m.group(1)


def test_the_pictures_draw_the_live_config_not_typed_numbers():
    assert '"/api/pipeline-state"' in _fn("renderDescAnims")
    templates = "".join(_fn(n) for n in ("daChunking", "daGraphWalk", "daFusion"))
    for key in KEYS:
        assert f'v["{key}"]' in templates, key


def test_turning_description_mode_on_draws_them():
    assert "renderDescAnims()" in _fn("applyDescs")
