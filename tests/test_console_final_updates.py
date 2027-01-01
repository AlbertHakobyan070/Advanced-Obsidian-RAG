"""The console's final update requests (after 0.34.0):

1. a Models comparison's shared evidence was built as a <section>, which the tab rule
   `section{display:none}` hides, so it never showed;
2. the Query tab shows the running model and switches the saved default (then offers :8051's restart);
3. the header groups its controls (status pill, split restart button, icon toggles);
4. a comparison exports as .md and .json;
5. the model table sits below the overlap section and exports as .csv / copies as markdown, and the
   frozen Output select says it is frozen;
6. the OCR tab has a guide to plugging in other OCR engines.

The pure helpers live in the `cmp:pure-begin` … `cmp:pure-end` block and run under node here.
"""
import json
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _fn(name: str) -> str:
    start = HTML.index(name)
    return HTML[start:HTML.index("\n}\n", start)]


def _pure_block() -> str:
    start = HTML.index("/* cmp:pure-begin")
    return HTML[start:HTML.index("/* cmp:pure-end */", start)]


def _node(scenario_js: str) -> dict:
    harness = textwrap.dedent("""
        const M = new Function(__BLOCK__ + "; return {cmpGlanceRows, cmpCsv, cmpGlanceMarkdown, " +
          "cmpTreeMarkdown, qmChoices, answerNote};")();
        const out = {};
        __SCENARIO__
        console.log(JSON.stringify(out));
    """).replace("__BLOCK__", json.dumps(_pure_block())).replace("__SCENARIO__", scenario_js)
    r = subprocess.run([NODE, "-"], input=harness, capture_output=True, text=True, encoding="utf-8",
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _script() -> str:
    return "\n".join(re.findall(r"<script>(.*?)</script>", HTML, flags=re.S))


# A generated two-branch tree whose branches share their evidence, as POST /compare returns it.
TREE = {
    "q": "What is gradient descent?", "mode": "query", "ms": 25682,
    "branches": [
        {"id": "a", "label": "Default", "confidence": "HIGH", "answer": "Steepest descent [1].",
         "generation": {"model": "auto", "served_model": "qwen-x", "ms": 8147,
                        "usage": {"input_tokens": 6755, "output_tokens": 300}},
         "sources": [{"id": "s1", "n": 1, "label": "Jurafsky, p.83", "cited": True, "text": "4.7 GRADIENT"},
                     {"id": "s2", "n": 2, "label": "Canvas, \"ML\"", "cited": False, "text": "w, b"}]},
        {"id": "b", "label": "Other, model", "confidence": "LOW", "answer": "It descends.",
         "generation": {"model": "m2", "ms": 9717, "usage": {"input_tokens": 6620, "output_tokens": 11}},
         "sources": [{"id": "s1", "n": 1, "label": "Jurafsky, p.83", "cited": False, "text": "4.7 GRADIENT"},
                     {"id": "s2", "n": 2, "label": "Canvas, \"ML\"", "cited": True, "text": "w, b"}]},
    ],
    "comparison": {"pairwise": [{"left": "a", "right": "b", "depth": 2, "overlap": 2,
                                 "overlap_rate": 1.0, "jaccard": 1.0}]},
}


# ---- 1. the shared evidence is visible ----------------------------------------------------

def test_no_script_builds_a_section_the_tab_rule_would_hide():
    assert "section{display:none}" in HTML          # the rule that hid the shared evidence
    assert not re.search(r"[`\"']<section\b", _script())
    shared = _fn("function cmpSharedEvidence(ids,branches,generated){")
    assert '<div class="qcmp-shared" role="region" aria-label="Shared evidence">' in shared


# ---- 2. the Query tab's model -------------------------------------------------------------

def test_the_query_tab_shows_the_running_model_and_a_switch():
    # 0.35: the switch moved from the toolbar into the composer's model picker
    top = HTML[HTML.index('<div class="q-top">'):HTML.index('<div class="q-composer">')]
    assert 'id="q-model-msg"' in top
    composer = HTML[HTML.index('<div class="q-composer">'):HTML.index('<div class="q-actions">')]
    for marker in ('id="qm-pill"', 'id="q-model-now"', 'id="q-model-save"'):
        assert marker in composer, marker
    load = _fn("async function loadQueryCatalogs(){")
    assert "qmRender();" in load


def test_saving_the_model_writes_the_default_and_offers_the_restart():
    save = _fn("async function qmSave(){")
    assert 'api("/api/settings",{method:"POST"' in save
    assert '"generation.provider":c.provider' in save and '"generation.model"' in save
    assert 'id="q-model-restart"' in save
    assert '$("#q-model-restart").onclick=()=>$("#rag-restart").click();' in save


@needs_node
def test_model_choices_put_the_running_one_first_and_mark_unusable_ones():
    out = _node("""
        const providers=[{name:"freellmapi",model:"auto",available:true},
          {name:"kimi",model:"k2",available:false,key_present:false,api_key_env:"MOONSHOT_API_KEY"}];
        const options={dimensions:{model:{branches:[
          {provider:"claude",model:"claude-opus-5-5",label:"Opus 5.5",available:true},
          {provider:"freellmapi",model:"auto",label:"dup",available:true}]}}};
        out.c=M.qmChoices(providers,options,{backend:"freellmapi",model:"auto"});
        out.none=M.qmChoices([],null,null);
    """)
    keys = [c["key"] for c in out["c"]]
    assert keys == ["freellmapi|auto", "kimi|k2", "claude|claude-opus-5-5"]     # no duplicate
    assert out["c"][0]["active"] is True and out["c"][2]["active"] is False
    assert out["c"][1]["available"] is False and out["c"][1]["why"] == "missing MOONSHOT_API_KEY"
    assert out["none"] == []


# ---- 3. the header --------------------------------------------------------------------------

def test_the_header_groups_status_restart_and_toggles():
    hdr = HTML[HTML.index("<header>"):HTML.index("</header>")]
    assert '<span class="st hstat" role="group" aria-label="Service status">' in hdr
    assert hdr.index('id="dot-manage"') > hdr.index("hstat") and hdr.index('id="dot-rag"') > hdr.index("hstat")
    split = hdr[hdr.index('<span class="hsplit"'):]
    assert split.index('id="rag-restart"') < split.index('<details class="hmenu" id="hrestart-menu">') \
        < split.index('id="all-restart"')
    assert re.search(r'id="desc-toggle"[^>]*aria-pressed="false"', hdr)
    assert re.search(r'id="desc-toggle"[^>]*aria-label="Descriptions"', hdr)
    assert 'descBtn.setAttribute("aria-pressed",on?"true":"false")' in _fn("function applyDescs(on){")
    theme = _fn("function applyTheme(t){")
    assert 'themeBtn.innerHTML=icon(cur.mode==="dark"?"moon":"sun");' in theme
    assert 'themeBtn.setAttribute("aria-label",' in theme


def test_restart_both_reports_on_the_visible_split_button():
    once = _fn("async function restartAllOnce(confirmed){")
    assert 'lbl=$("#rag-restart-lbl")' in once
    assert '$("#hrestart-menu").open=false' in once
    assert 'lbl.textContent="restart :8051"' in once


def _run_page(function: str, harness: str):
    """Run one of the page's functions under node. `harness` defines what it calls and logs one JSON value."""
    r = subprocess.run([NODE, "-"], input=_fn(function) + "\n}\n" + textwrap.dedent(harness), capture_output=True,
                       text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_restart_both_says_that_the_console_closes_for_good():
    """With security.serve_only switched on no new console comes: the page says so at once, and not as a failure."""
    out = _run_page("async function restartAllOnce(confirmed){", """
        const els = {}, $ = k => els[k] ??= {style: {}, click() {}};
        const state = {timers: {}, ragApi: "http://q"}, uiConfirm = async () => true, ragLogTail = async () => "";
        let now, tick, answers, restarting, seen;
        Date.now = () => now;
        const setInterval = f => { tick = f; return 1; }, clearInterval = id => { if (id === 1) tick = null; };
        const report = () => $("#rag-restart-out").style, toast = () => {};
        const showRagFailure = (...a) => { seen.push([Math.round(now / 1000), ...a]); report().display = ""; };
        const watchRagReady = () => seen.push([Math.round(now / 1000), "watching :8051"]);
        const api = async (path, opts) => {
          if (opts) return {port: 8051, console: {restarting, boot_id: "old"}};
          const a = answers.length > 1 ? answers.shift() : answers[0];
          if (!a) throw new Error("Failed to fetch");
          return a;
        };
        const run = async (r, a) => {
          [now, tick, seen, restarting, answers] = [0, null, [], r, a];
          await restartAllOnce(true);
          for (let i = 0; i < 100 && tick; i++) { now += 1000; await tick(); }
          return seen;
        };
        (async () => {
          const old = {boot_id: "old", restart_aborted: null}, off = {...old, restart_aborted: "a job was queued"};
          console.log(JSON.stringify({
            closes: await run(false, [old, null]),
            calledOff: await run(false, [old, null, null, null, old, off]),
            dot: els["#dot-manage"].className,
            again: [await run(false, [old, null, {boot_id: "new"}]), report().display],
            lost: await run(true, [old, null]),
            back: await run(true, [old, null, {boot_id: "new"}]),
            stays: await run(true, [old, off]),
          }));
        })();
    """)
    # said at once and only once: the console's own answer says it, no look has to prove it. :8051 is still waited for
    (at, title, why, log, then, look), watching = out["closes"]
    assert (at, look, log) == (0, "done", None) and "closes for good" in title and watching == [0, "watching :8051"]
    assert "security.serve_only" in why and "MCP server" in then and "http://q/health" in then
    # taken back when the console calls its exit off, however many looks failed or found it still there before
    assert [said[1] for said in out["calledOff"]] == [title, "watching :8051", "the console was not restarted"]
    assert out["calledOff"][2][2] == "a job was queued" and out["dot"] == "dot ok"
    # and hidden when somebody starts the console again meanwhile
    assert [said[1] for said in out["again"][0]] == [title, *["watching :8051"] * 2] and out["again"][1] == "none"
    # with a new console to come, it ends as before
    assert out["lost"][0][1].startswith("the console did not come back") and out["lost"][0][0] > 90
    assert out["back"] == [[3, "watching :8051"]]
    assert [said[1:3] for said in out["stays"]] == [["the console was not restarted", "a job was queued"]]


@needs_node
def test_a_query_api_that_never_gets_ready_is_not_called_a_crash():
    """Over a wrong security: value it answers every request with that error, which no page may read (no CORS then)."""
    title, why, log = _run_page("function watchRagReady(lbl,reset,t0,onReady){", """
        const els = {}, $ = k => els[k] ??= {}, state = {ragApi: "http://q"}, toast = () => {};
        const ragLogTail = async () => "the log", authFetch = async () => { throw new TypeError("Failed to fetch"); };
        let now = 0, tick, said;
        Date.now = () => now;
        const setInterval = f => { tick = f; return 1; }, clearInterval = () => { tick = null; };
        const showRagFailure = (...a) => { said = a; };
        (async () => {
          watchRagReady({}, () => {}, 0, () => {});
          while (tick) { now += 3000; await tick(); }
          console.log(JSON.stringify(said));
        })();
    """)
    assert "never reported ready" in title and log == "the log"
    assert "config.yaml" in why and "http://q/health" in why


# ---- 4 + 5. exports, table position, frozen Output ---------------------------------------

def test_the_model_table_comes_after_the_overlap_section_and_both_export():
    render = _fn("function renderComparison(data){")
    assert render.index("qcmp-pairs") < render.index("cmpGlance(data,branches,stats)")
    for bid in ("qcmp-dl-md", "qcmp-dl-json"):
        assert f'id="{bid}"' in render, bid
    assert 'downloadText(cmpFileName(data,"json"),JSON.stringify(data,null,2),"application/json")' in render
    assert "cmpTreeMarkdown(data,stats)" in render
    glance = _fn("function cmpGlance(data,branches,stats){")
    assert 'id="qcmp-dl-csv"' in glance and 'id="qcmp-copy-table"' in glance


@needs_node
def test_the_table_exports_as_csv_and_markdown():
    out = _node(f"""
        const t={json.dumps(TREE)};
        const rows=M.cmpGlanceRows(t.branches,{{a:{{ttft:750}}}});
        out.rows=rows;out.csv=M.cmpCsv(rows);out.md=M.cmpGlanceMarkdown(rows);
    """)
    assert out["rows"][0] == {"branch": "Default", "model": "auto", "served_model": "qwen-x",
                              "confidence": "HIGH", "generation_s": 8.15, "first_token_s": 0.75,
                              "input_tokens": 6755, "output_tokens": 300, "est_usd": None}
    lines = out["csv"].split("\r\n")
    assert lines[0] == ("branch,model,served_model,confidence,generation_s,first_token_s,"
                        "input_tokens,output_tokens,est_usd")
    assert lines[2].startswith('"Other, model",m2,,LOW,9.72,,6620,11,')   # a comma is quoted
    assert out["md"].splitlines()[2].startswith("| Default | auto | qwen-x | HIGH | 8.15 | 0.75 |")


@needs_node
def test_the_tree_exports_as_markdown_with_shared_evidence_once():
    out = _node(f"out.md=M.cmpTreeMarkdown({json.dumps(TREE)},null);")
    md = out["md"]
    assert md.startswith("# What is gradient descent?\n")
    assert "## At a glance" in md and "## Default" in md and "## Other, model" in md
    assert "Steepest descent [1]." in md and "served: qwen-x" in md
    assert md.count("4.7 GRADIENT") == 1                      # shared evidence, listed once
    assert "cited by Default" in md and "cited by Other, model" in md
    assert "overlap@2 2/2 (100%)" in md


@needs_node
def test_the_note_under_an_answer_says_cut_off_and_what_the_audit_found():
    checks = [{"n": 1, "coverage": 0.1, "flag": True}, {"n": 2, "coverage": 0.2, "flag": True},
              {"n": 3, "coverage": 1.0, "flag": False}]
    cases = {
        "plain": {"generation": {"truncated": False}, "audit": None, "citations": [{"n": 1, "supported": None}]},
        "none": {},                                                  # a /search result, an older API
        "cut": {"generation": {"truncated": True}},
        "free": {"audit": {"checks": checks, "dropped_markers": [9], "uncited": False, "overall": None}},
        "uncited": {"audit": {"checks": [], "dropped_markers": [], "uncited": True, "overall": None}},
        # the model judged 1 and 2, so their word overlap is no longer the last word
        "flag": {"audit": {"checks": checks, "dropped_markers": [], "overall": "FLAG"},
                 "verification": {"overall": "PASS"},
                 "citations": [{"n": 1, "supported": False}, {"n": 2, "supported": True}]},
        "passed": {"audit": {"checks": [], "dropped_markers": [], "overall": "PASS"},
                   "citations": [{"n": 1, "supported": True}]},
        "failed": {"audit": {"checks": [], "dropped_markers": [], "overall": "UNKNOWN", "error": "E: proxy\n down"}},
    }
    out = _node(f"for(const [k,a] of Object.entries({json.dumps(cases)}))out[k]=M.answerNote(a);")
    assert out["plain"] == out["none"] == ""
    assert "Cut off" in out["cut"] and "max_tokens" in out["cut"]
    assert "overlap" in out["free"] and "[1], [2]" in out["free"] and "[9]" in out["free"]
    assert out["uncited"] == "Cites no source"
    assert "no support" in out["flag"] and "[1]" in out["flag"] and "[2]" not in out["flag"]
    assert "every citation" in out["passed"]
    assert out["failed"] == "Citation audit failed: E: proxy down"          # one line


@needs_node
def test_both_markdown_exports_carry_the_note():
    note = "Cut off"
    tree = json.loads(json.dumps(TREE))
    tree["branches"][0]["generation"]["truncated"] = True
    out = _node(f"out.md=M.cmpTreeMarkdown({json.dumps(tree)},null);out.whole=M.cmpTreeMarkdown({json.dumps(TREE)},null);")
    assert out["md"].count(note) == 1 and out["md"].index("Steepest descent") < out["md"].index(note)
    assert note not in out["whole"]
    r = subprocess.run([NODE, "-"], input=_pure_block() + _fn("function resultToMarkdown(r){") + "\n}\n" + """
        console.log(resultToMarkdown({q:"q",answer:"First,",confidence:"UNKNOWN",generation:{truncated:true}}));
    """, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.index("First,") < r.stdout.index(note) < r.stdout.index("## Sources")


def test_every_place_that_draws_an_answer_shows_the_note_escaped():
    assert "esc(note)" in _fn("function answerNoteHtml(a){")
    assert "audit:j.audit" in _fn("function showQueryResult(q,j,stream){")
    assert "citations:j.citations" in _fn("function showQueryResult(q,j,stream){")
    for where, call in (("function renderResult(){", "answerNoteHtml(r)"),
                        ("function renderComparison(data){", "answerNoteHtml(b)"),
                        ("function cmpLivePaint(live){", "answerNoteHtml(c.row)"),
                        ("async function runGraphAnswer(merge){", "answerNoteHtml(j)")):
        assert call in _fn(where), where


def test_the_frozen_output_select_says_so():
    markup = HTML[HTML.index('<label class="q-tool"><span>Output'):]
    assert '<i class="q-lock" id="q-compare-mode-lock" hidden>' in markup[:400]
    choices = _fn("function renderCompareChoices(){")
    assert 'if(dim==="provider"||dim==="model"){mode.value="query";mode.disabled=true}' in choices
    assert '$("#q-compare-mode-lock").hidden=!mode.disabled;' in choices
    assert "#tab-query .q-tool select:disabled{" in HTML


# ---- 6. the OCR guide -----------------------------------------------------------------------

def test_the_ocr_tab_has_an_engine_guide():
    ocr = HTML[HTML.index('<section id="tab-ocr">'):]
    assert 'id="os-guide"' in ocr[:4000]
    guide = _fn("function osGuideHtml(){")
    for needle in ("pdf.vlm_ocr_presets", "pdf.vlm_ocr.preset", "pdf.paddle_ocr.base_url",
                   "POST /ocr", "GET /health", "pdf.ocr_engine", "src/ocr_studio/engines.py",
                   "TESSDATA_PREFIX", "/chat/completions"):
        assert needle in guide, needle
    assert '$("#os-guide").onclick=()=>openModal("Add or switch an OCR engine",osGuideHtml());' in HTML
