"""Ingest tab: a left sidebar with four pages, and the Advanced job page (0.37.0)."""
import re
from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "webui" / "index.html").read_text(encoding="utf-8")
PAGES = ["add", "graph", "advanced", "vault"]


def _tab(name: str) -> str:
    a = HTML.index(f'<section id="tab-{name}">')
    return HTML[a:HTML.index("</section>", a)]


def _panel(page: str) -> str:
    ing = _tab("ingest")
    a = ing.index(f'data-ipage-panel="{page}"')
    ends = [ing.find(f'data-ipage-panel="{p}"', a + 1) for p in PAGES]
    ends = [e for e in ends if e > a]
    return ing[a:min(ends) if ends else len(ing)]


def _js_fn(name: str) -> str:
    a = HTML.index(f"function {name}(")
    return HTML[a:HTML.index("\n}", a)]


def test_the_sidebar_lists_four_pages_in_order():
    ing = _tab("ingest")
    assert 'role="tablist" aria-label="Ingest pages"' in ing
    assert re.findall(r'data-ipage="(\w+)"', ing) == PAGES


def test_each_page_holds_its_cards():
    add, graph, adv, vault = (_panel(p) for p in PAGES)
    for el in ('id="inbox-rows"', 'id="fx-converted"', 'id="cg-groups"'):
        assert el in add, el
    assert 'id="graph-ingest"' in graph
    assert 'id="job-kind"' in adv and 'id="btn-queue"' in adv
    assert 'id="fv-page"' in vault
    assert "<details" not in adv          # the advanced form is a page now, not a fold


def test_add_documents_reads_as_a_flow():
    add = _panel("add")
    assert 'class="ing-flow"' in add
    assert add.count('class="ing-arrow') >= 2


def test_every_page_has_a_badge():
    ing = _tab("ingest")
    for p in PAGES:
        assert f'id="ing-badge-{p}"' in ing
    assert "function setIngestBadge(" in HTML
    assert 'setIngestBadge("add",' in HTML


def test_the_page_is_remembered_and_the_ocr_prefill_opens_advanced():
    fn = _js_fn("setIngestPage")
    assert '"ledger-ingest-page"' in fn and "s-off" in fn
    a = HTML.index('if(q==="ocr_vlm")')
    assert 'setIngestPage("advanced")' in HTML[a:a + 600]


KINDS = ("ingest_pdfs", "ingest_notebooks", "ingest_code", "ingest_canvas", "index_append",
         "index_rebuild", "rebuild_bm25", "recalibrate", "route_pointers", "map")
FIELDS = ("p-include p-exclude p-output p-maxpages p-pages p-ocr p-chunking p-noimages "
          "p-nb-output p-nb-figs p-nb-noout p-code-include p-code-exclude").split()


def _const(name: str) -> str:
    a = HTML.index(f"const {name}=")
    return HTML[a:HTML.index("};", a)]


def test_job_kinds_are_cards_in_four_groups():
    assert 'id="job-kind-cards" role="radiogroup"' in _panel("advanced")
    groups = _const("KIND_GROUPS")
    for g in ("ingest:", "index:", "metadata:", "maps:"):
        assert g in groups
    for k in KINDS:
        assert f'"{k}"' in groups, k
    assert '"other"' in _js_fn("renderKindCards")      # a kind in no group still gets a card


def test_every_field_sits_in_a_group():
    for f in FIELDS:
        i = HTML.index(f'id="{f}"')
        start = HTML.rfind('<fieldset class="cj-group"', 0, i)
        assert start != -1 and HTML.find("</fieldset>", start, i) == -1, f


def test_the_queue_and_the_preview_build_params_one_way():
    assert "function customJobParams(" in HTML
    a = HTML.index('$("#btn-queue").onclick')
    assert "customJobParams()" in HTML[a:a + 300]
    fn = _js_fn("refreshJobPreview")
    assert '"/api/jobs/preview"' in fn and "customJobParams()" in fn
    assert "btn.disabled=err" in fn                # an error keeps Queue off ...
    assert "show(error,true)" in fn and "show(e.message,true)" in fn
    assert "seq!==_jobPvSeq" in fn                 # ... but only the newest answer decides
    assert 'id="job-preview"' in _panel("advanced")


def test_placeholders_come_from_the_live_config(management_module):
    keys = re.findall(r'"([a-z_]+\.[a-z_.]+)"', _const("CJ_DEFAULT_KEYS"))
    assert keys and set(keys) <= set(management_module.PIPELINE_STATE_KEYS)
    assert '"/api/pipeline-state"' in _js_fn("fillJobDefaults")


def test_the_sidebar_reuses_the_settings_layout_rules():
    assert ":is(#tab-settings,#tab-ingest) .set-layout{display:grid" in HTML
    assert ":is(#tab-settings,#tab-ingest) .s-off{display:none!important}" in HTML
