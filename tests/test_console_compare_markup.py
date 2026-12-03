"""The Query tab's comparison tree for the 0.34 demo (contract 2.5).

The Compare menu gains Models and Profiles from GET /compare/options; each generated branch shows
its model, generation.ms, generation.usage tokens and an est. cost; evidence every branch shares
is listed once; and, with Live output on, POST /compare/stream types every branch into its own
column, falling back to POST /compare.

The decisions live in one DOM-free block (`cmp:pure-begin` … `cmp:pure-end`), so the tests below
run it under node exactly as the page runs it, against fake /compare/options payloads and fake
stream events. The rest pins the markup and wiring the page needs.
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
COLOUR_LITERAL = r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\("

# GET /compare/options as contract 2.5 shapes it, plus the 0.33 profile dimension.
OPTIONS = {
    "branch_limits": {"search": 6, "query": 3, "min": 2},
    "dimensions": {
        "preset": {"mode": "search", "branches": [{"id": "baseline", "label": "Config baseline"}]},
        "profile": {"mode": "search", "purpose": "same question, different depth",
                    "branches": [{"id": "profile_fast", "label": "profile:fast", "profile": "fast"},
                                 {"id": "profile_strict", "label": "profile:strict", "profile": "strict"}]},
        "reranker": {"mode": "search", "branches": []},
        "provider": {"mode": "query", "branches": []},
        "model": {"mode": "query", "branches": [
            {"id": "model_claude_claude-haiku-5-5", "label": "Claude Haiku 5.5", "note": "fastest",
             "provider": "claude", "model": "claude-haiku-5-5", "available": True, "unavailable_reason": None},
            {"id": "model_claude_claude-opus-5-5", "label": None, "note": None,
             "provider": "claude", "model": "claude-opus-5-5", "available": True, "unavailable_reason": None},
            {"id": "model_openai_api_gpt-x", "label": "OpenAI API", "note": "pay as you go",
             "provider": "openai_api", "model": "gpt-x", "available": False,
             "unavailable_reason": "OPENAI_API_KEY is not set"},
        ]},
    },
}


def _pure_block() -> str:
    start = HTML.index("/* cmp:pure-begin")
    return HTML[start:HTML.index("/* cmp:pure-end */", start)]


def _run_node(scenario_js: str) -> dict:
    """Run `scenario_js` with the block's functions in scope and OPTIONS as `options`; it fills `out`."""
    harness = textwrap.dedent("""
        const M = new Function(__BLOCK__ + "; return {cmpDims, cmpOptionChoices, cmpEstCost, cmpUsd, " +
          "cmpSharedIds, cmpLiveState, cmpStreamStep, cmpAtEnd, cmpModelProblems, CMP_FOLLOW_SLACK, CMP_PRICES};")();
        const options = __OPTIONS__;
        const out = {};
        __SCENARIO__
        console.log(JSON.stringify(out));
    """).replace("__BLOCK__", json.dumps(_pure_block())).replace("__OPTIONS__", json.dumps(OPTIONS)) \
        .replace("__SCENARIO__", scenario_js)
    r = subprocess.run([NODE, "-"], input=harness, capture_output=True, text=True, encoding="utf-8",
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _fn(name: str) -> str:
    start = HTML.index(name)
    return HTML[start:HTML.index("\n}\n", start)]


# ---- the Compare menu and its choices, run under node --------------------------------

def test_the_pure_block_stays_free_of_the_dom():
    # the page's own `state` object (state.x) is not reachable under node
    assert not re.search(r"\bdocument\b|\$\(|\$\$\(|toast\(|\besc\(|\bstate\.\w", _pure_block())


@needs_node
def test_models_and_profiles_are_offered_only_when_the_options_list_them():
    out = _run_node("""
        const keys = o => M.cmpDims(o).map(([k]) => k);
        out.none = keys(null);
        out.all = keys(options);
        const noModel = JSON.parse(JSON.stringify(options)); delete noModel.dimensions.model;
        out.noModel = keys(noModel);
        const noList = JSON.parse(JSON.stringify(options)); noList.dimensions.model = {mode: "query"};
        out.noList = keys(noList);
        out.labels = M.cmpDims(options).map(([, label]) => label);
    """)
    assert out["none"] == ["preset", "reranker", "provider"]          # an older query API
    assert out["all"] == ["preset", "profile", "reranker", "provider", "model"]
    assert out["noModel"] == ["preset", "profile", "reranker", "provider"]
    assert out["noList"] == ["preset", "profile", "reranker", "provider"]
    assert out["labels"] == ["Presets", "Profiles", "Rerankers", "LM backends", "Models"]


@needs_node
def test_model_branches_post_provider_and_model_and_unavailable_ones_say_why():
    out = _run_node("out.c = M.cmpOptionChoices(options, 'model');")
    haiku, opus, gpt = out["c"]
    assert haiku["id"] == haiku["key"] == "model_claude_claude-haiku-5-5"   # the server's postable id
    assert haiku["patch"] == {"provider": "claude", "model": "claude-haiku-5-5"}
    assert haiku["label"] == "Claude Haiku 5.5" and haiku["detail"] == "fastest"
    assert not haiku.get("disabled")
    assert opus["label"] == "claude-opus-5-5" and opus["detail"] == "claude-opus-5-5"   # no label or note
    assert gpt["disabled"] is True and gpt["detail"] == "OPENAI_API_KEY is not set"
    assert "unavailable" in gpt["description"] and "OPENAI_API_KEY" in gpt["description"]
    assert gpt["patch"] == {"provider": "openai_api", "model": "gpt-x"}


@needs_node
def test_profile_branches_post_the_profile_name():
    out = _run_node("out.c = M.cmpOptionChoices(options, 'profile'); out.none = M.cmpOptionChoices({}, 'model');")
    assert [c["patch"] for c in out["c"]] == [{"profile": "fast"}, {"profile": "strict"}]
    assert [c["label"] for c in out["c"]] == ["fast", "strict"]
    assert [c["id"] for c in out["c"]] == ["profile_fast", "profile_strict"]
    assert out["none"] == []


# ---- per-branch numbers --------------------------------------------------------------

def test_the_price_table_is_the_demo_table_and_names_its_source():
    # USD per 1M input / output tokens, as checked against the Claude API reference (cached
    # 2026-11-03). A price change has to be made here on purpose, not drift.
    table = HTML[HTML.index("const CMP_PRICES={"):HTML.index("};", HTML.index("const CMP_PRICES={"))]
    assert '"claude-haiku-5-5":{in:0.10,out:0.50,over:{tokens:100000,in:0.50,out:2.50}}' in table
    assert '"claude-sonnet-5-5":{in:2,out:10}' in table
    assert '"claude-opus-5-5":{in:4,out:20}' in table
    assert '"claude-fable-5-2":{in:8,out:40}' in table
    note = HTML[:HTML.index("const CMP_PRICES={")]
    assert "Claude API reference" in note[note.rindex("/*"):]


@needs_node
def test_the_est_cost_is_tokens_times_list_price_and_never_guessed():
    out = _run_node("""
        const u = (i, o) => ({input_tokens: i, output_tokens: o});
        out.opus = M.cmpEstCost('claude-opus-5-5', u(6184, 197));
        out.haiku = M.cmpEstCost('claude-haiku-5-5', u(6184, 62));
        out.haikuLong = M.cmpEstCost('claude-haiku-5-5', u(120000, 1000));
        out.unknown = M.cmpEstCost('some-other-model', u(1000, 1000));
        out.noUsage = M.cmpEstCost('claude-opus-5-5', null);
        out.halfUsage = M.cmpEstCost('claude-opus-5-5', {input_tokens: 10});
        out.usd = [0.028676, 0.0006492, 0.00004, 1.5, 0.013378].map(M.cmpUsd);
    """)
    assert out["opus"]["usd"] == pytest.approx((6184 * 4 + 197 * 20) / 1e6)
    assert out["opus"]["rate"] == {"in": 4, "out": 20}
    assert out["haiku"]["usd"] == pytest.approx((6184 * 0.10 + 62 * 0.50) / 1e6)
    assert out["haikuLong"]["rate"] == {"in": 0.5, "out": 2.5}          # over 100K input tokens
    assert out["haikuLong"]["usd"] == pytest.approx((120000 * 0.5 + 1000 * 2.5) / 1e6)
    assert out["unknown"] is None and out["noUsage"] is None and out["halfUsage"] is None
    assert out["usd"] == ["$0.029", "$0.0006", "< $0.0001", "$1.50", "$0.013"]


@needs_node
def test_evidence_is_shared_only_when_every_branch_that_retrieved_has_the_same_list():
    out = _run_node("""
        const b = (ids, extra) => Object.assign({sources: ids.map(id => ({id}))}, extra || {});
        out.same = M.cmpSharedIds([b(['a', 'b']), b(['a', 'b']), b(['z'], {retrieval_error: true})]);
        out.order = M.cmpSharedIds([b(['a', 'b']), b(['b', 'a'])]);
        out.subset = M.cmpSharedIds([b(['a', 'b']), b(['a'])]);
        out.one = M.cmpSharedIds([b(['a'])]);
        out.emptyLast = M.cmpSharedIds([b(['a', 'b']), b(['a', 'b']), b([])]);
        out.emptyFirst = M.cmpSharedIds([b([]), b(['a', 'b']), b(['a', 'b'])]);
        out.allEmpty = M.cmpSharedIds([b([]), b([])]);
    """)
    assert out["same"] == ["a", "b"]      # a branch whose retrieval failed is not counted
    assert out["order"] is None and out["subset"] is None and out["one"] is None
    # a branch that retrieved nothing (a gate that abstained) has different evidence, not a share
    assert out["emptyLast"] is None and out["emptyFirst"] is None and out["allEmpty"] is None


# ---- POST /compare/stream events (contract 2.5), run under node ------------------------

@needs_node
def test_stream_events_fill_each_branch_column_independently():
    out = _run_node("""
        const live = M.cmpLiveState([{id: 'h', label: 'Haiku', model: 'claude-haiku-5-5'}, {id: 'o', label: 'Opus'}], 1000);
        const step = (ev, d, now) => M.cmpStreamStep(live, ev, d === undefined ? undefined : JSON.stringify(d), now);
        out.r = [
          step('ping-like', {x: 1}, 1001),
          step('branch_retrieval', {branch: 'h', sources: [{id: 'a'}], retrieval: {top_k: 4}}, 1100),
          step('branch_retrieval', {branch: 'o', sources: [{id: 'a'}]}, 1150),
          step('branch_delta', {branch: 'h', text: 'Fast '}, 1400),
          step('branch_delta', {branch: 'o', text: 'Slow'}, 1900),
          step('branch_delta', {branch: 'h', text: 'answer.'}, 1500),
          step('branch_delta', {branch: 'h', text: ''}, 1600),
          step('branch_delta', {branch: 'nope', text: 'x'}, 1700),
          step('branch_done', {branch: 'h', row: {answer: 'Fast answer.', confidence: 'HIGH'}}, 1800),
        ];
        const snap = x => JSON.parse(JSON.stringify(x));
        out.h = snap(live.cols.h); out.o = snap(live.cols.o); out.genT0 = live.genT0;
        step('branch_retrieval', {branch: 'h', sources: []}, 2000);   // after generation began: no new start
        out.genT0After = live.genT0;
        out.done = step('done', {mode: 'query', branches: []}, 2500);
        out.final = live.final;
        const l2 = M.cmpLiveState([{id: 'x'}], 0);
        out.err = M.cmpStreamStep(l2, 'error', JSON.stringify({error: 'overloaded', status: 529}), 10);
        out.failure = l2.failure;
        try { M.cmpStreamStep(l2, 'branch_delta', 'not json', 11); out.threw = false } catch (e) { out.threw = true }
    """)
    assert out["r"] == [None, "h", "o", "h", "o", "h", None, None, "h"]
    h, o = out["h"], out["o"]
    # generation starts at the last branch_retrieval (1150), the origin generation.ms has too, so
    # the first token is timed from there, not from the Run press (1000): retrieval is not in it
    assert out["genT0"] == 1150 and out["genT0After"] == 1150
    assert h["text"] == "Fast answer." and h["ttft"] == 250 and h["last"] == 1500
    assert h["sources"] == [{"id": "a"}] and h["retrieval"] == {"top_k": 4}
    assert h["row"] == {"answer": "Fast answer.", "confidence": "HIGH"} and h["doneAt"] == 1800
    assert o["text"] == "Slow" and o["ttft"] == 750 and o["row"] is None and o["retrieval"] == {}
    assert out["done"] == "done" and out["final"] == {"mode": "query", "branches": []}
    assert out["err"] == "error" and out["failure"] == {"error": "overloaded", "status": 529}
    assert out["threw"] is True           # a payload that is not JSON is a broken stream


# ---- markup and wiring -----------------------------------------------------------------

def test_the_three_existing_compare_options_are_unchanged():
    assert ('<select id="q-compare-dim"><option value="preset">Presets</option><option value="reranker">'
            'Rerankers</option><option value="provider">LM backends</option></select>') in HTML


def test_compare_options_load_with_the_catalogs_and_only_a_404_hides_them():
    fetch = _fn("async function fetchCompareOptions(){")
    assert 'authFetch(state.ragApi+"/compare/options")' in fetch
    assert "if(r.status===404)return null;" in fetch                  # an older query API
    assert 'throw new Error(`/compare/options: ${apiDetail(j.detail||j.error)||`HTTP ${r.status}`}`)' in fetch
    load = _fn("async function loadQueryCatalogs(){")
    assert 'ragCall("/schema"),ragCall("/providers"),fetchCompareOptions()' in load
    assert "state.queryCatalog.optionsError].filter(Boolean)" in load  # a failure is reported, not hidden
    assert "renderCompareDims();renderCompareChoices();" in load


def test_a_model_tree_always_generates_answers():
    assert 'if(dim==="provider"||dim==="model"){mode.value="query";mode.disabled=true}' in HTML
    assert ('if(dim==="model"||dim==="profile")return cmpOptionChoices(state.queryCatalog.compareOptions,dim);'
            in HTML)


def test_live_compare_streams_with_the_token_and_falls_back_to_compare():
    run = _fn("async function runComparison(){")
    assert "if(mode===\"query\"&&liveOutputOn())await runCompareLive(body);" in run
    assert "cmpShowPending(body,\"\");" in run                          # a spinner per branch
    live = _fn("async function runCompareLive(body){")
    assert 'authFetch(state.ragApi+"/compare/stream"' in live
    assert '"Accept":"text/event-stream"' in live
    assert "if(r.status===404||r.status===405)" in live
    assert "/^text\\/event-stream/i.test(" in live
    assert '"the stream ended before its done event"' in live
    assert "return cmpLiveFailed(live)" in live                          # error is terminal: no re-run
    fallback = _fn("async function cmpFallback(body,live,why){")
    assert 'ragCall("/compare"' in fallback and "cmpShowPending(body," in fallback


@needs_node
def test_a_column_follows_its_text_until_the_viewer_scrolls_up():
    out = _run_node("""
        out.slack = M.CMP_FOLLOW_SLACK;
        out.atEnd = M.cmpAtEnd(1000, 500, 500);          // scrolled to the bottom
        out.nearEnd = M.cmpAtEnd(1000, 476, 500);        // within the slack: still following
        out.scrolledUp = M.cmpAtEnd(1000, 470, 500);     // the viewer moved up: stop following
        out.short = M.cmpAtEnd(300, 0, 500);             // nothing to scroll yet
    """)
    assert out == {"slack": 24, "atEnd": True, "nearEnd": True, "scrolledUp": False, "short": True}
    paint = _fn("function cmpLivePaint(live){")
    # the position is read before the text grows (a scroll event would arrive a frame late, after a
    # paint had already pulled the viewer back down), while typing and when the column settles
    assert paint.count("const follow=cmpAtEnd(ans.scrollHeight,ans.scrollTop,ans.clientHeight);") == 2
    assert paint.count("if(follow)ans.scrollTop=ans.scrollHeight;") == 2
    typing = paint[paint.index("if(c.text.length!==c.painted){"):]
    assert typing.index("const follow=cmpAtEnd(") < typing.index("renderAnswerBody(") < typing.index("if(follow)ans.scrollTop")
    assert "behavior" not in paint                                     # a jump, never a smooth scroll


def test_first_token_and_generation_share_their_origin_and_say_so():
    paint = _fn("function cmpLivePaint(live){")
    assert "liveMeterHtml({t0:live.genT0??live.t0,clock0:live.t0,ttft:c.ttft" in paint
    glance = _fn("function cmpGlance(data,branches,stats){")
    assert 'title="${CMP_GEN_TITLE}">Generation</th>' in glance
    assert 'title="${CMP_TTFT_TITLE}">First token</th>' in glance
    chips = _fn("function cmpGenChips(b,stat){")
    assert 'title="${CMP_GEN_TITLE}">generation <b>' in chips    # the bold time says what it is
    assert "from the start of generation" in HTML[HTML.index("const CMP_GEN_TITLE="):HTML.index("const CMP_TTFT_TITLE=")]
    assert "from the start of generation" in HTML[HTML.index("const CMP_TTFT_TITLE="):][:200]


@needs_node
def test_models_left_out_by_the_server_are_listed_not_hidden():
    out = _run_node("""
        const bad = JSON.parse(JSON.stringify(options));
        bad.dimensions.model.problems = ['providers.claude.models: 5 is a number, not a model id', '', 7];
        out.problems = M.cmpModelProblems(bad);
        out.none = M.cmpModelProblems(options);
        out.old = M.cmpModelProblems(null);
    """)
    assert out == {"problems": ["providers.claude.models: 5 is a number, not a model id"], "none": [], "old": []}
    choices = _fn("function renderCompareChoices(){")
    assert 'const problems=dim==="model"?cmpModelProblems(state.queryCatalog.compareOptions):[];' in choices
    assert "No usable models: /compare/options left every models: entry out (why below)." in choices
    assert '<p class="qcmp-problems">Left out of Models: ${problems.map(esc).join(" · ")}</p>' in choices


def test_the_ticking_columns_stay_out_of_the_polite_live_region():
    # the clocks, meters and typing text change several times a second; a screen reader hears the
    # run start and the finished tree, which replaces the whole region
    assert '<div id="q-compare-out" aria-live="polite">' in HTML
    columns = _fn("function cmpColumnsHtml(body,live,note){")
    assert '<div class="qcmp-grid" aria-live="off">' in columns


def test_a_generated_tree_shows_each_branchs_numbers_and_one_shared_evidence_list():
    render = _fn("function renderComparison(data){")
    assert "cmpGlance(data,branches,stats)" in render
    assert "cmpGenChips(b,stats&&stats[b.id])" in render
    assert "cmpSharedEvidence(shared,branches,generated)" in render
    chips = _fn("function cmpGenChips(b,stat){")
    for field in ("g.ms", "u.input_tokens", "u.output_tokens", "cmpEstCost(g.model,u)"):
        assert field in chips, field
    glance = _fn("function cmpGlance(data,branches,stats){")
    assert "not a bill" in glance and 'aria-label="Branches at a glance"' in glance


def test_the_new_compare_css_uses_theme_tokens_only():
    start = HTML.index("/* the tree with generated answers (0.34)")
    css = HTML[start:HTML.index("@media(max-width:1120px)", start)]
    bodies = re.findall(r"\{([^{}]*)\}", css)
    assert len(bodies) > 15, "the 0.34 comparison CSS is missing or truncated"
    for body in bodies:
        assert not re.search(COLOUR_LITERAL, body), body
