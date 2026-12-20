"""Knowledge maps in the console: the "map" button and dialog, the tracker cards, the Graph tab's
read-only maps and the custom `map` job kind.

The small decisions (the step text of a running map, the line a failed job is reported by, when
pasted links count as PDFs) run here under node; the rest pins the markup and wiring.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _fn(name: str) -> str:
    start = HTML.index(f"function {name}(")
    return HTML[start:HTML.index("\n}", start) + 2]


def _const(name: str) -> str:
    m = re.search(rf"^const {name}=.*$", HTML, re.M)
    assert m, name
    return m.group(0)


@needs_node
def test_the_step_text_the_failure_line_and_the_pdf_link_check():
    src = "\n".join([_fn("kmStepText"), _fn("lastMeaningfulLine"), _const("isPdfUrl"), _const("allPdfUrls")])
    scenario = src + """
    const out = {
      step: kmStepText({done: 7, total: 13, line: "[7/13] extract u07"}),
      gap: kmStepText({done: 2, total: 5, line: "[2/5] gap-fill u03: 4 of 6 nodes"}),
      bare: kmStepText({done: 41, total: 42, line: "page.number=41/42"}),
      none: kmStepText(null),
      failed: lastMeaningfulLine("loading\\nFAILED: grounded ratio 0.41 is below 0.6\\nNEXT: checkpoints are kept\\n\\n"),
      error: lastMeaningfulLine("ERROR: pass exactly one of --chapter or --pages\\n"),
      last: lastMeaningfulLine("one\\ntwo  \\n\\n"),
      empty: lastMeaningfulLine(""),
      pdf: [allPdfUrls("https://old.cba.am/EN/lalaws/custom.pdf"), allPdfUrls("https://x.org/a.PDF?dl=1\\n\\nhttps://y.org/b.pdf"),
            allPdfUrls("https://x.org/a.pdf\\nhttps://x.org/page"), allPdfUrls("  \\n"), isPdfUrl("https://x.org/pdf/view")],
    };
    console.log(JSON.stringify(out));
    """
    r = subprocess.run([NODE, "-"], input=scenario, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert o["step"] == "Step: extract 7/13"
    assert o["gap"] == "Step: gap-fill 2/5"
    assert o["bare"] == "Step 41/42" and o["none"] == ""
    assert o["failed"] == "FAILED: grounded ratio 0.41 is below 0.6"        # not the NEXT: line after it
    assert o["error"] == "ERROR: pass exactly one of --chapter or --pages"
    assert o["last"] == "two" and o["empty"] == ""
    assert o["pdf"] == [True, True, False, False, False]


def test_pdf_rows_get_a_map_button_that_opens_the_dialog():
    assert 'class="btn fx-map"' in HTML and '$$(".fx-map").forEach(b=>b.onclick=()=>kmDialog(b.dataset.name,"converted"))' in HTML
    assert 'class="btn ibx-map"' in HTML and '$$(".ibx-map").forEach(b=>b.onclick=()=>kmDialog(b.dataset.name,"inbox"))' in HTML
    dlg = _fn("kmDialog")
    assert '"/api/km/inspect?"' in dlg and '"/api/km/escalate"' in dlg
    assert "already_mapped" in dlg and "replace:replace||undefined" in dlg and "kmTrack(res)" in dlg
    assert "esc(r.source_note)" in dlg                     # server text is escaped


def test_the_tracker_persists_and_polls_the_jobs():
    assert 'const KM_KEY="noetrix.km.escalations";' in HTML
    assert "setInterval(kmTick,3000)" in _fn("kmPoll")
    check = _fn("kmCheck")
    assert '"/api/jobs/"+encodeURIComponent(id)' in check and "jobLastLine(bad.id)" in check
    assert "log?tail=200" in _fn("jobLastLine")            # the log route caps tail at 500
    assert 'state.ragApi+"/health"' in _fn("kmCheckRag")
    boot = HTML[HTML.index("state.booted=true;"):][:200]
    assert "kmRender();kmPoll();" in boot


def test_graph_tab_lists_maps_and_keeps_them_read_only():
    assert '<div class="gx-km" id="gx-km"></div>' in HTML
    assert "gxKmLoad()" in _fn("gxOpen")
    assert '"/api/km/maps/canvas?"' in _fn("gxLoadMap") and '"/api/km/maps/delete"' in _fn("gxKmRemove")
    for fn in ("gxSave", "gxDelete", "gxAddNode", "gxAddEdge", "gxToggleConnect"):
        assert "state.gx.km" in _fn(fn), fn
    assert "km:null" in _fn("gxLoad")                       # a vault canvas restores editing


def test_custom_job_offers_the_map_kind():
    assert '<option value="map">map (knowledge map)</option>' in HTML
    assert 'id="jf-map"' in HTML and "map:\"Build a knowledge map" in HTML
    assert "params={pdf:$(\"#p-map-pdf\").value.trim(),pages:pages||undefined,chapter:chapter||undefined," in HTML


def test_query_graph_walk_shows_map_nodes_and_names_the_maps():
    """A walked knowledge-map node shows its title, map and pages; it is generated, so it is
    ticked through its routed_ids (its bridged PDF chunks), never sent to /answer itself."""
    tree = _fn("renderGraphTree")
    assert 'const km=n.kind==="map"' in tree and "n.pages.join" in tree and "n.map_title" in tree
    assert '"Map summary (generated)"' in tree
    assert "n.routed_ids" in tree and "data-routed" in tree
    assert "st.map_walk" in _fn("runGraphExpand") and "staged knowledge map(s)" in _fn("runGraphExpand")


@needs_node
def test_an_unreadable_map_is_named_even_when_it_is_the_only_one():
    src = """
    const el={innerHTML:""},state={gx:{maps:[],mapsSkipped:[{map:"a<b>/pages-1-2",reason:"x"}]}};
    const $=s=>s==="#gx-km"?el:{value:""},fmt=String,esc=s=>String(s).replace(/</g,"&lt;").replace(/>/g,"&gt;");
    """ + _fn("gxKmRender") + """
    gxKmRender();const named=el.innerHTML;
    state.gx.mapsSkipped=[];gxKmRender();
    console.log(JSON.stringify([named,el.innerHTML]));
    """
    r = subprocess.run([NODE, "-"], input=src, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    named, none = json.loads(r.stdout)
    assert "a&lt;b&gt;/pages-1-2" in named and "<b>/pages" not in named
    assert none == ""
