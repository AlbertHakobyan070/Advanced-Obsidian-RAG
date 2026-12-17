"""Console quick fixes (after 0.36.0):

1. the tab bar drew two parallel lines: <nav id="nav"> sits inside <header> and both carried
   a border-bottom, 40px apart;
2. the Ledger's stat cards sat flush on the cards below them, and the Chunk files card was
   wider than the window (the page scrolled sideways);
3. the Ingest tab's "Maintenance · Quick actions" card held three buttons that belong
   elsewhere: Rebuild BM25 now sits on the Ledger's Index health card, Recalibrate (dry-run)
   in Vault → Draft edits, the VLM OCR prefill in the OCR tab;
4. lists that can outgrow their card are capped and get a "View all" dialog;
5. the tabs run Ledger, Ingest, Query, Vault, Documents, Graph, Jobs, OCR, Eval, Settings, Info;
6. the Ledger's five stat cards are compact (the detail line no longer inherits the value's
   line box, and Index health's button sits in its label row);
7. the chunk-file table's columns can be resized by dragging a header's edge;
8. the Chunk files card lists the registered vaults with a Switch shortcut.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")


def _rule(selector: str) -> str:
    """The body of the first CSS rule whose selector is exactly `selector`."""
    m = re.search(r"(?m)^" + re.escape(selector) + r"\{([^}]*)\}", HTML)
    assert m, f"no CSS rule for {selector}"
    return m.group(1)


def _tab(name: str) -> str:
    """One tab's markup: from its <section> to the next tab's (sections never nest)."""
    start = HTML.index(f'<section id="tab-{name}"')
    nxt = HTML.find('<section id="tab-', start + 1)
    return HTML[start:nxt if nxt != -1 else len(HTML)]


def _opening_tag(elem_id: str) -> str:
    start = HTML.index(f'id="{elem_id}"')
    return HTML[HTML.rindex("<", 0, start):HTML.index(">", start) + 1]


# 1 · one line under the tabs

def test_the_header_draws_no_second_line_under_the_tab_bar():
    assert "border" not in _rule("header")
    # the tab bar keeps its own line, the one that stays
    assert "border-bottom:1px solid var(--line)" in _rule("nav")
    # and the nav really is inside the header (the reason the two lines stacked)
    head = HTML[HTML.index("<header>"):HTML.index("</header>")]
    assert '<nav id="nav">' in head


# 2 · Ledger spacing

def test_the_stat_cards_keep_a_gap_above_the_next_row():
    assert "margin-bottom:18px" in _rule("#stats")


def test_domains_and_chunk_files_split_evenly_inside_the_window():
    assert 'class="grid g2 ledger-shelf"' in _tab("ledger")
    # minmax(0,1fr) twice: equal halves that may shrink below their content (plain 1fr
    # floors at it, so long file names stretched the right card past the window)
    assert "grid-template-columns:minmax(0,1fr) minmax(0,1fr)" in _rule("#tab-ledger .ledger-shelf")
    # and the two-column split still collapses on a narrow screen, where the chunk-file list
    # goes back to a fixed cap (there is no row height left to fill)
    assert "@media(max-width:860px){#tab-ledger .ledger-shelf{grid-template-columns:1fr}" in HTML
    assert "flex:1 1 0;min-height:180px" in _rule("#tab-ledger .ledger-shelf>.panel:last-child>.scrollbox")


# 3 · the Maintenance card's buttons live where their work is

def test_the_ingest_tab_has_no_quick_actions_card():
    # comments may still name the old card (they say where its buttons went)
    ingest = re.sub(r"(?s)<!--.*?-->", "", _tab("ingest"))
    assert "Quick actions" not in ingest
    assert ">Maintenance<" not in ingest
    assert "data-quick" not in ingest


def test_rebuild_bm25_sits_on_the_index_health_card():
    start = HTML.index('title="Are the two derived indexes')
    card = HTML[start:HTML.index("</div>`", start) + 7]
    assert 'data-quick="rebuild_bm25"' in card
    # the drift message and the shelf explainer point at it, not at the removed card
    assert "Ingest → Quick actions" not in HTML


def test_recalibrate_dry_run_sits_in_the_vault_tab():
    assert 'data-quick="recalibrate_dry"' in _tab("vault")


def test_the_vlm_ocr_prefill_sits_in_the_ocr_tab_and_switches_to_ingest():
    assert 'data-quick="ocr_vlm"' in _tab("ocr")
    start = HTML.index('const b=e.target.closest("[data-quick]")')
    handler = HTML[start:HTML.index("\n});", start)]
    # delegated: the Index health card is re-rendered every 10 s, a bound onclick would be lost
    assert 'document.addEventListener("click",async e=>{' in HTML[start - 60:start]
    assert 'navTo("ingest")' in handler
    assert 'kind:"rebuild_bm25"' in handler and "dry_run:true" in handler


# 4 · capped lists with View all

def test_every_list_that_could_stretch_its_card_is_capped_with_view_all():
    for elem_id in ("cg-groups", "cv-preview-out"):
        tag = _opening_tag(elem_id)
        assert "data-viewall=" in tag and "scrollbox" in tag, elem_id
    assert "data-viewall=" in _opening_tag("cg-preview")
    assert "max-height:30vh;overflow:auto" in _rule("#cg-preview")
    # table bodies: the capped box is the scrollbox around them
    for body_id in ("inbox-rows", "fx-converted", "v-staged"):
        start = HTML.index(f'id="{body_id}"')
        box = HTML[HTML.rindex('<div class="scrollbox"', 0, start):start]
        assert "data-viewall=" in box, body_id


def test_view_all_moves_the_box_into_the_dialog_and_back():
    start = HTML.index('$$("[data-viewall]").forEach(box=>{')
    js = HTML[start:HTML.index("\n});", start)]
    # moved, not cloned: renderers find rows by id and row buttons keep their handlers
    assert "cloneNode" not in js
    assert "d.append(box)" in js and "home.replaceWith(box)" in js
    assert "d.showModal()" in js
    # wide: the selector must outrank .ui-dlg's own 480px width, declared later in the file
    assert "width:min(1200px" in _rule(".ui-dlg.vw-dlg")
    # the button shows only while the box overflows its cap
    assert "box.scrollHeight<=box.clientHeight" in js


# 5 · tab order

def test_the_tabs_run_ledger_ingest_query_vault_documents_then_the_rest():
    head = HTML[HTML.index("<header>"):HTML.index("</header>")]
    assert re.findall(r'<button data-tab="(\w+)"', head) == [
        "ledger", "ingest", "query", "vault", "docs", "graph", "jobs", "ocr", "eval",
        "settings", "info"]


# 6 · compact stat cards

def test_the_stat_cards_detail_line_is_its_own_tight_block():
    assert "display:block" in _rule("#stats .stat .v small")
    assert "line-height:1.35" in _rule("#stats .stat .v small")
    assert "clamp(" in _rule("#stats .stat .v")
    start = HTML.index('$("#stats").innerHTML=`')
    tpl = HTML[HTML.rindex("let healthHtml;", 0, start):HTML.index("</div>`;", start)]
    # a <br> before <small> put the detail inside the 26px value's line box
    assert "<br><small>" not in tpl
    # Index health: the button lives in the label row, not on a row of its own
    k = tpl[tpl.index("<span>Index health</span>"):]
    assert k.index('data-quick="rebuild_bm25"') < k.index("${healthHtml}")


# 7 · resizable columns

def test_the_chunk_file_table_has_resizable_columns():
    assert '<table data-resizable="jsonl">' in _tab("ledger")
    start = HTML.index('$$("table[data-resizable]").forEach(t=>{')
    js = HTML[start:HTML.index("\n});", start)]
    assert '"ledger-colw:"+t.dataset.resizable' in js        # remembered per table
    assert "ths.slice(0,-1)" in js                            # the last column takes the rest
    assert "pointerdown" in js and "dblclick" in js           # drag, and reset
    assert "cursor:col-resize" in _rule(".col-grip")


# 8 · vault shortcut

def test_the_chunk_files_card_lists_vaults_with_a_switch_shortcut():
    ledger = _tab("ledger")
    assert 'id="led-vaults"' in ledger and 'id="led-vaults-manage"' in ledger
    start = HTML.index("async function loadLedgerVaults(")
    fn = HTML[start:HTML.index("\n}\n", start)]
    assert 'api("/api/vaults")' in fn
    # Switch runs the same confirm → switch → restart flow as Settings → Vaults
    assert "switchVault(b.dataset.path)" in HTML
    assert 'setGroupPick("vaults")' in HTML


# 9 · order within the Ledger cards and the Query composer; the selected pill

def test_gaps_come_before_the_mix_and_vaults_before_the_chunk_files():
    ledger = _tab("ledger")
    assert ledger.index('id="led-gaps"') < ledger.index('id="led-mix"')
    assert ledger.index('id="led-vaults"') < ledger.index('id="jsonl-rows"')


def test_the_composer_shows_the_shortcuts_left_and_the_model_pill_right():
    meta = HTML[HTML.index('<div class="q-compose-meta">'):HTML.index('<div class="q-actions">')]
    assert meta.index('class="q-shortcuts"') < meta.index('class="qm-wrap"')
    assert "margin-left:auto" in _rule("#tab-query .qm-wrap")
    assert "margin-left" not in _rule("#tab-query .q-shortcuts")


def test_the_selected_answer_compare_graph_pill_is_a_tint_not_a_solid_fill():
    on = _rule("#tab-query .q-subs .qsub.on")
    assert "background:var(--amber)" not in on
    assert "color-mix(in srgb,var(--amber) 18%,transparent)" in on
