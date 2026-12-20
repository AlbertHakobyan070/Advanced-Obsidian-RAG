"""Ingest → Graph & canvases page and the Graph tab's canvas chips (0.37.0)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
API = (ROOT / "manage_api.py").read_text(encoding="utf-8")


def _section(tab: str) -> str:
    a = HTML.index(f'<section id="tab-{tab}">')
    return HTML[a:HTML.index("</section>", a)]


def _graph_page() -> str:
    ing = _section("ingest")
    a = ing.index('data-ipage-panel="graph"')
    return ing[a:ing.index('data-ipage-panel="vault"')]


def _fn(name: str) -> str:
    a = HTML.index(f"function {name}(")
    return HTML[a:HTML.index("\n}", a)]


def test_the_page_has_the_drop_zone_staging_list_status_and_banner():
    page = _graph_page()
    for el in ('id="cv-drop"', 'id="cv-pick"', 'id="cv-status-strip"', 'id="cv-canvases"',
               'id="cv-make-all"', 'id="idx-fresh-ingest"'):
        assert el in page, el
    assert re.search(r'id="cv-staged"[^>]*data-viewall', page)
    assert 'id="idx-fresh-graph"' in _section("graph")


def test_dropped_canvases_go_to_the_staging_folder():
    fn = _fn("uploadCanvases")
    assert 'fd.append("subdir","_canvas")' in fn and '"/api/upload"' in fn


def test_a_chip_says_one_of_three_states_and_owns_up_to_its_limit():
    fn = _fn("canvasChip")
    for label in ("not indexed", "changed since indexed", ">indexed<"):
        assert label in fn, label
    assert "retag" in fn                     # the mtime rule can miss a change: the tooltip says so


def test_the_banner_never_guesses_and_reuses_the_restart_flow():
    fn = _fn("renderFreshness")
    assert '"/api/index/freshness"' in fn and "f.stale===null" in fn and "query api down" in fn.lower()
    assert '$("#rag-restart").click()' in HTML
    assert 'renderFreshness($("#idx-fresh-ingest"))' in HTML
    assert 'renderFreshness($("#idx-fresh-graph"))' in HTML


def test_the_ledger_says_when_8051_still_serves_the_old_index():
    a = HTML.index('<section id="tab-ledger"')
    assert 'class="idx-fresh" id="idx-fresh-ledger"' in HTML[a:HTML.index("</section>", a)]
    assert 'renderFreshness($("#idx-fresh-ledger"))' in _fn("loadOverview")
    a = HTML.index('e.target.closest("[data-quick]")')
    click = HTML[a:HTML.index("\n});", a)]
    assert re.search(r'q==="rebuild_bm25"\?"[^"]*restart :8051 after it finishes', click)


def test_the_graph_tab_asks_for_status_and_shows_chips():
    load = _fn("gxLoadFiles")
    assert "status:1" in load
    assert "canvasChip(" in _fn("gxRenderFiles")


def test_make_all_asks_first_and_stops_at_the_first_error():
    fn = _fn("makeAllWalkable")
    assert fn.index("uiConfirm(") < fn.index("makeWalkable(")
    assert "break" in fn
    assert '"/api/canvas/reindex"' in _fn("makeWalkable")


def test_place_sends_the_row_and_remembers_the_destination():
    a = HTML.index('$("#cv-staged").addEventListener("click"')
    block = HTML[a:HTML.index("\n});", a)]
    assert '"/api/canvas/place"' in block and "pickVaultFolder()" in block
    assert '"ledger-canvas-dest"' in block


def test_every_route_the_page_calls_exists():
    names = ("uploadCanvases", "loadStagedCanvases", "loadCanvasStatus", "renderFreshness", "makeWalkable")
    called = {u for n in names for u in re.findall(r'"(/api/[a-z_/]+)', _fn(n))}
    assert called
    for route in called:
        assert re.search(rf'@app\.(get|post)\("{re.escape(route)}"', API), route


def test_bulk_make_walkable_leaves_out_canvases_the_config_excludes():
    a = HTML.index("async function makeAllWalkable(")
    fn = HTML[a:HTML.index("\n}", a)]
    assert "cvBulk(" in fn
    bulk = HTML[HTML.index("function cvBulk("):]
    assert ".excluded" in bulk[:bulk.index("\n")]          # the bulk set itself leaves them out
    chip = HTML[HTML.index("function canvasChip("):]
    chip = chip[:chip.index("\n}")]
    assert "s.excluded" in chip and "canvas.skip_roots refuses" in chip
    assert "Make all changed walkable" not in HTML
