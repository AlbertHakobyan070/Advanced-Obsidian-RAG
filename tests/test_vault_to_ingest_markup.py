"""Vault tab → Send to Ingest, and the Ingest tab's From the vault page (0.37.0)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
API = (ROOT / "manage_api.py").read_text(encoding="utf-8")


def _section(tab: str) -> str:
    a = HTML.index(f'<section id="tab-{tab}">')
    return HTML[a:HTML.index("</section>", a)]


def _fn(name: str) -> str:
    a = HTML.index(f"function {name}(")
    return HTML[a:HTML.index("\n}", a)]


def test_every_vault_row_can_be_ticked_and_says_its_path():
    row = _fn("vFileRow")
    chk = row[row.index("const chk="):row.index(";", row.index("const chk="))]
    assert 'data-path="${esc(f.path)}"' in chk
    assert not chk.startswith("const chk=f.in_rag?")       # no longer only for indexed files
    assert "f.in_rag?" in chk and "data-sf=" in chk         # the indexed key rides along when there is one


def test_one_toggle_feeds_both_selections():
    fn = _fn("vToggle")
    assert "state.vaultSel" in fn and "state.vaultPick" in fn
    assert "chk.dataset.sf" in fn                           # metadata staging stays indexed-only


def test_send_buttons_sit_in_the_vault_tab():
    vault = _section("vault")
    assert 'id="v-send"' in vault and 'id="ver-send"' in vault


def test_sent_paths_survive_a_reload_and_open_the_page():
    fn = _fn("addFromVault")
    assert 'setIngestPage("vault")' in fn and 'navTo("ingest")' in fn
    assert '"ledger-from-vault"' in _fn("saveFromVault")


def test_the_page_has_the_list_the_tick_the_plan_and_queue():
    page = _section("ingest")[_section("ingest").index('id="fv-page"'):]
    for el in ('id="fv-list"', 'id="fv-allow-unknown"', 'id="fv-queue"'):
        assert el in page, el
    assert re.search(r'id="fv-plan"[^>]*data-viewall', page)


def test_queue_asks_first_and_sends_the_paths_not_the_plan():
    fn = _fn("fvQueue")
    assert fn.index("uiConfirm(") < fn.index('"/api/ingest/from_vault/queue"')
    body = fn[fn.index('"/api/ingest/from_vault/queue"'):]
    assert "paths:state.fromVault" in body and "new:" not in body


def test_every_route_the_page_calls_exists():
    called = {u for n in ("fvPlan", "fvQueue") for u in re.findall(r'"(/api/[a-z_/]+)', _fn(n))}
    assert called == {"/api/ingest/from_vault/plan", "/api/ingest/from_vault/queue"}
    for route in called:
        assert re.search(rf'@app\.post\("{re.escape(route)}"', API), route


def test_queue_keeps_what_it_did_not_queue_and_shows_a_refusal():
    fn = _fn("fvQueue")
    assert "queued_paths" in fn and "state.fromVault=[]" not in fn
    assert "e.body" in fn and "#fv-msg" in fn


# ---- the inbox plan: what the card names is what the request calls -----------------

def test_pages_or_an_ocr_engine_send_a_default_pdf_to_the_route_that_takes_them():
    """The inbox route takes no pages and the page never sent it an engine: the card said
    "OCR paddle · pages 1-50" and the whole book was ingested with the configured engine."""
    pick = _fn("pdfViaInbox")
    for part in ('g.kind==="pdf"', 'g.lane==="default"', "!g.cfg.pages", "!g.cfg.ocr"):
        assert part in pick, part
    # one condition for the card and for both requests, so they cannot name different routes
    assert 'pdfViaInbox(g)?"inbox lane (dup-guarded)":"ingest-pdfs"' in _fn("groupEndpoint")
    assert "if(pdfViaInbox(g))continue;" in _fn("customGroupBodies")
    assert "P.groups.filter(pdfViaInbox)" in _fn("defaultPdfBodies")
    for name in ("groupEndpoint", "customGroupBodies", "defaultPdfBodies"):
        assert 'g.lane==="default"' not in _fn(name), name
    body = _fn("customGroupBodies")
    assert "gg.ocr_engine=g.cfg.ocr" in body and "gg.pages=g.cfg.pages" in body


def test_a_refused_plan_says_what_is_wrong_with_it():
    """ingest_custom answers a bad plan with "bad plan" and the reasons under `problems`."""
    assert "[r.error,...(r.problems||[])]" in _fn("postIngestCustom")
