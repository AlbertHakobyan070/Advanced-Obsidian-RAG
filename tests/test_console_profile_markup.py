"""The Query tab's Profile select (0.34): a named execution profile on every request the tab makes.

The server's profiles come from GET /schema `profiles`; the chosen one is sent as `profile` with
Ask (/query, /query/stream), Search (/search), Compare (/compare, /compare/stream: in every
branch, unless the tree compares profiles) and the graph's /answer; it is remembered per vault in
the browser, and the effective-settings echo names the profile the server applied.

The decisions live in one DOM-free block (`qp:pure-begin` … `qp:pure-end`), run here under node
with a fake localStorage; the rest pins the markup and wiring.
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

# GET /schema `profiles` as src/profiles.py ships them, plus a vault's own profile.
PROFILES = {
    "fast": {"rerank": "none", "auto_preset": False, "audit_mode": "off"},
    "balanced": {"rerank_pool": 40, "audit_mode": "deterministic"},
    "strict": {"rerank_pool": 0, "audit_mode": "full"},
    "custom": {"lanes": ["dense"], "rerank": "none", "top_k": 8, "audit_mode": "full"},
}


def _pure_block() -> str:
    start = HTML.index("/* qp:pure-begin")
    return HTML[start:HTML.index("/* qp:pure-end */", start)]


def _run_node(scenario_js: str) -> dict:
    """Run `scenario_js` with the block's functions in scope, PROFILES as `profiles`, and a fake
    localStorage factory `store(map, failing)`; it fills `out`."""
    harness = textwrap.dedent("""
        const M = new Function(__BLOCK__ + "; return {qpKey, qpRecall, qpRemember, qpSummary, qpOptions, qpEffective, qpEchoName, qpTreeAudit, qpTreeAuditNote, qpRetryDelay, QP_RETRY_MAX};")();
        const profiles = __PROFILES__;
        const store = (map, failing) => ({
          getItem: k => { if (failing) throw new Error("blocked"); return k in map ? map[k] : null; },
          setItem: (k, v) => { if (failing) throw new Error("blocked"); map[k] = String(v); },
          removeItem: k => { if (failing) throw new Error("blocked"); delete map[k]; },
        });
        const out = {};
        __SCENARIO__
        console.log(JSON.stringify(out));
    """).replace("__BLOCK__", json.dumps(_pure_block())).replace("__PROFILES__", json.dumps(PROFILES)) \
        .replace("__SCENARIO__", scenario_js)
    r = subprocess.run([NODE, "-"], input=harness, capture_output=True, text=True, encoding="utf-8",
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _fn(name: str) -> str:
    start = HTML.index(name)
    return HTML[start:HTML.index("\n}\n", start)]


def _src(sig: str) -> str:
    """A whole top-level function of the page, signature to closing brace, to run under node."""
    return _fn(sig) + "\n}\n"


def _line(sig: str) -> str:
    """A one-line definition of the page."""
    start = HTML.index(sig)
    return HTML[start:HTML.index("\n", start)] + "\n"


def _assign(head: str) -> str:
    """A handler the page assigns, e.g. $("#q-profile").onchange=e=>{…};"""
    start = HTML.index(head)
    return HTML[start:HTML.index("\n};\n", start)] + "\n};\n"


# DOM-ish stubs for running page functions under node: elements are plain objects made on first use
STUBS = """
const els = {};
const cls = () => { const s = new Set(); return {add: c => s.add(c), remove: c => s.delete(c),
  contains: c => s.has(c), toggle: (c, on) => (on ? s.add(c) : s.delete(c))}; };
const $ = sel => els[sel] || (els[sel] = {value: "", textContent: "", title: "", innerHTML: "",
  disabled: false, style: {}, classList: cls()});
const store = {};
const localStorage = {getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); },
  removeItem: k => { delete store[k]; }};
const toasts = [];
const toast = (m, err) => { toasts.push(m); };
const flush = () => new Promise(r => setImmediate(r));
"""


def _run_page(stubs_js: str, parts: list[str], scenario_js: str) -> dict:
    """Run real page functions under node: STUBS, the test's own stubs, the qp:pure block, the
    `parts` (functions cut from the page), then the async `scenario_js`, which fills `out`."""
    body = "\n".join([STUBS, "const profiles = __PROFILES__;", stubs_js, _pure_block(), *parts, scenario_js])
    script = ("const out = {};\n(async () => {\n" + body.replace("__PROFILES__", json.dumps(PROFILES)) +
              "\n})().then(() => console.log(JSON.stringify(out)),"
              " e => { console.error(e && e.stack || e); process.exit(1); });\n")
    r = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, encoding="utf-8",
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# ---- the decisions, run under node ---------------------------------------------------------

def test_the_pure_block_stays_free_of_the_dom():
    assert not re.search(r"\bdocument\b|\$\(|\$\$\(|toast\(|\besc\(|\bstate\.\w|\blocalStorage\b",
                         _pure_block())


@needs_node
def test_the_choice_is_remembered_per_vault_and_config_default_forgets_it():
    out = _run_node("""
        const map = {}, s = store(map);
        out.a = M.qpRemember(s, 'g:/vaults/custom', 'custom');
        out.b = M.qpRemember(s, '<vault-drive>', 'fast');
        out.recallA = M.qpRecall(s, 'g:/vaults/custom');
        out.recallB = M.qpRecall(s, '<vault-drive>');
        out.recallOther = M.qpRecall(s, 'c:/elsewhere');
        out.noVault = M.qpRemember(s, null, 'strict');
        out.recallNoVault = M.qpRecall(s, null);
        out.keys = Object.keys(map).sort();
        M.qpRemember(s, 'g:/vaults/custom', '');            // Config default
        out.afterDefault = M.qpRecall(s, 'g:/vaults/custom');
        out.keysAfter = Object.keys(map).sort();
        try { M.qpRecall(store({}, true), 'g:/vaults/custom'); out.readThrew = false } catch (e) { out.readThrew = true }
        try { M.qpRemember(store({}, true), 'g:/vaults/custom', 'x'); out.writeThrew = false } catch (e) { out.writeThrew = true }
    """)
    assert out["a"] is True and out["b"] is True
    assert out["recallA"] == "custom" and out["recallB"] == "fast" and out["recallOther"] == ""
    assert out["noVault"] is False and out["recallNoVault"] == ""     # nothing written for an unknown vault
    assert out["keys"] == ["ledger-qprofile:<vault-drive>", "ledger-qprofile:g:/vaults/custom"]
    assert out["afterDefault"] == "" and out["keysAfter"] == ["ledger-qprofile:<vault-drive>"]
    # a storage failure reaches the caller, which reports it (toast), instead of vanishing here
    assert out["readThrew"] is True and out["writeThrew"] is True


@needs_node
def test_the_options_are_config_default_then_the_servers_profiles():
    out = _run_node("""
        out.loaded = M.qpOptions(profiles, 'custom');
        out.missing = M.qpOptions(profiles, 'retired');
        out.pending = M.qpOptions(null, 'custom');
        out.none = M.qpOptions({}, '');
        out.noneSaved = M.qpOptions({}, 'custom');
    """)
    assert [o["value"] for o in out["loaded"]] == ["", "fast", "balanced", "strict", "custom"]
    assert out["loaded"][0]["label"] == "Config default"
    custom = out["loaded"][4]
    assert custom["label"] == "custom" and not custom.get("missing")
    assert custom["title"] == "lanes dense · rerank none · top_k 8 · audit_mode full"   # what it fills
    # a remembered name the server does not list stays listed, marked, and cannot be picked
    assert out["missing"][-1]["value"] == "retired" and out["missing"][-1]["missing"] is True
    assert out["missing"][-1].get("disabled") is True and "not offered" in out["missing"][-1]["label"]
    # before /schema answers it is listed as it is, not yet called missing
    assert [o["value"] for o in out["pending"]] == ["", "custom"] and not out["pending"][1].get("missing")
    assert [o["value"] for o in out["none"]] == [""]                       # an API without profiles
    assert out["noneSaved"][-1]["missing"] is True


@needs_node
def test_a_failed_profile_list_is_said_in_the_select():
    out = _run_node("""
        out.failed = M.qpOptions(null, '', '/schema: could not reach http://127.0.0.1:8051 (Failed to fetch)');
        out.failedSaved = M.qpOptions(null, 'custom', '/schema: HTTP 503');
        out.loaded = M.qpOptions(profiles, '', 'an older error');
    """)
    last = out["failed"][-1]
    assert [o["value"] for o in out["failed"]] == ["", "__qp_unavailable__"]
    assert last["disabled"] is True and last["label"] == "Profile list unavailable" and "8051" in last["title"]
    assert [o["value"] for o in out["failedSaved"]] == ["", "custom", "__qp_unavailable__"]
    assert not any(o.get("unavailable") for o in out["loaded"])          # a known list has no such entry


@needs_node
def test_a_remembered_profile_the_server_no_longer_lists_is_not_sent():
    # e.g. the Mac back on a config without the Custom profile: sending it would fail every
    # Ask, Search and Compare, so the config default answers until the server lists it again
    out = _run_node("""
        out.listed = M.qpEffective(profiles, 'custom');
        out.gone = M.qpEffective({fast: {}, balanced: {}, strict: {}}, 'custom');
        out.olderApi = M.qpEffective({}, 'custom');
        out.notLoaded = M.qpEffective(null, 'custom');
        out.none = M.qpEffective(profiles, '');
    """)
    assert out == {"listed": "custom", "gone": "", "olderApi": "", "notLoaded": "custom", "none": ""}
    render = _fn("function qpRender(){")
    assert "sel.value=eff;" in render and "toast(" in render          # said, not silent
    assert 'state.qpWarned!==`${state.vaultKey}|${cur}`' in render      # once per vault and name
    # the list loads when the Query tab is shown, in any mode, once boot knows the address: not only
    # when Compare opens, or Ask (the default mode) would send the missing name before anything
    # could know it is missing; other tabs still never call :8051 for it
    load = _fn("function maybeLoadCompareCatalog(){")
    assert 'if(state.catalogsLoaded||!state.booted||!$("#tab-query").classList.contains("on"))return;' in load
    assert 'state.qsub!=="compare"' not in load
    start = HTML.index('$("#nav").addEventListener("click"')
    assert 'if(b.dataset.tab==="query")maybeLoadCompareCatalog();' in HTML[start:HTML.index("\n});", start)]
    boot = HTML[HTML.index("state.booted=true;"):][:80]
    assert "maybeLoadCompareCatalog();" in boot


@needs_node
def test_a_vault_switch_re_keys_the_profile_memory():
    # The demo's sequence: on main, switch to Custom, (restart :8051), pick custom, reload, switch
    # back. The pick must land under Custom's key and main must send nothing.
    out = _run_page("""
        const vaults = {main: "<vault-drive>", custom: "<demo-data>/custom"};
        let current = vaults.main;
        async function api(path, opts) {
          if (path === "/api/vaults") return {current, vaults: Object.values(vaults).map(p =>
            ({path: p, label: p.split("/").pop(), current: p === current}))};
          if (path === "/api/vaults/switch") { current = JSON.parse(opts.body).path; return {ok: true}; }
          throw new Error("unexpected " + path);
        }
        const uiConfirm = async () => true;
        let restartOffers = [];                                   // the switch's "restart both now?"
        const restartAll = confirmed => { restartOffers.push(confirmed); };
        const loadVaults = () => {}, loadSettings = () => {}, qhMigrate = () => {}, qhRender = () => {};
        let loads = 0;
        const loadQueryCatalogs = () => { loads++; };
        const setTimeout = () => 0, clearTimeout = () => {};
        const state = {booted: true, catalogsLoaded: true, catalogSeq: 0, catalogRetries: 0, catalogRetryTimer: 0,
          vaultKey: null, qProfile: "", qProfilePending: false, qpWarned: "",
          queryCatalog: {profiles, schemaError: ""}};
        $("#tab-query").classList.add("on");
    """, [_line("const esc=s=>"), _line("function normVault(p){"), _line("function vaultName(p){"),
          _src("async function loadActiveVault(){"), _src("async function switchVault(path){"),
          _src("function qpRender(){"), _src("function qpRestore(){"), _assign('$("#q-profile").onchange=e=>{'),
          _src("function maybeLoadCompareCatalog(){"), _src("function catalogRetryLater(){"),
          _src("function refreshQueryCatalogs(){"), _line("function afterRagRestart(){"),
          _src("function setTriState(body,id,key){"), _src("function buildQueryBody(q,retrieveOnly){")], """
        await loadActiveVault();                                  // the page opens on main
        out.bootKey = state.vaultKey;
        await switchVault(vaults.custom); await flush();         // switch to Custom
        out.switchKey = state.vaultKey; out.switchChip = $("#vault-chip").textContent; out.switchLoads = loads;
        out.restartOffers = restartOffers.slice();
        $("#q-profile").onchange({target: {value: "custom"}});   // pick custom
        out.stored = Object.assign({}, store);
        state.vaultKey = null; state.qProfile = "";               // a reload on Custom
        await loadActiveVault();
        out.reloadBody = buildQueryBody("x", true);
        await switchVault(vaults.main); await flush();            // back to main
        out.backKey = state.vaultKey; out.backProfile = state.qProfile; out.backBody = buildQueryBody("x", true);
        current = vaults.custom; const before = loads;           // switched elsewhere, then :8051 restarted
        afterRagRestart(); await flush();
        out.restartKey = state.vaultKey; out.restartProfile = state.qProfile; out.restartLoads = loads - before;
    """)
    main, custom = "<vault-drive>", "<demo-data>/custom"
    assert out["bootKey"] == main
    assert out["switchKey"] == custom and out["switchChip"] == "vault · custom"
    assert out["switchLoads"] == 1                                # the lists reload after the switch
    assert out["restartOffers"] == [True]                         # accepted: restart both, already confirmed
    assert out["stored"] == {f"ledger-qprofile:{custom}": "custom"}   # not under main's key
    assert out["reloadBody"]["profile"] == "custom"
    assert out["backKey"] == main and out["backProfile"] == "" and "profile" not in out["backBody"]
    assert out["restartKey"] == custom and out["restartProfile"] == "custom" and out["restartLoads"] == 1
    # the restart's ready branch is where afterRagRestart runs: the :8051 button hands it
    # to watchRagReady, which calls it only once /health says ready
    restart = HTML[HTML.index('$("#rag-restart").onclick='):]
    restart = restart[:restart.index("\n};\n")]
    assert "watchRagReady(lbl,reset,t0,s=>{toast(`query API ready ✓ (${s}s)`);afterRagRestart()});" in restart
    watch = HTML[HTML.index("function watchRagReady("):]
    watch = watch[:watch.index("\n}\n")]
    assert re.search(r'if\(h&&h\.ready\)\{clearInterval\(poll\);reset\(\);\s*\$\("#dot-rag"\)\.className="dot ok";onReady\(secs\(\)\);return\}', watch)


@needs_node
def test_a_failed_list_is_retried_while_the_query_tab_is_open():
    out = _run_page("""
        const timers = [];
        const setTimeout = (fn, ms) => { timers.push({fn, ms}); return timers.length; };
        const clearTimeout = () => {};
        let tabOpen = true, fail = true, calls = 0, hold = null;
        els["#tab-query"] = {classList: {contains: c => c === "on" && tabOpen}};
        async function ragCall(path) {
          calls++; if (hold) await hold;
          if (fail) throw new Error(`${path}: could not reach http://127.0.0.1:8051 (Failed to fetch)`);
          return path === "/schema" ? {presets: {code: {}}, profiles} : {providers: [], active: null};
        }
        async function fetchCompareOptions() { return null; }
        const renderQueryPresetOptions = () => {}, renderCompareDims = () => {}, renderCompareChoices = () => {}, qmRender = () => {};
        const qpRender = () => {}, cmpDims = () => [], cmpOptionChoices = () => [];
        const state = {booted: true, catalogsLoaded: false, catalogSeq: 0, catalogRetries: 0, catalogRetryTimer: 0,
          queryProviderActive: null, queryCatalog: {presets: [], providers: [], profiles: null, compareOptions: null,
          schemaError: "", providersError: "", optionsError: ""}};
    """, [_src("async function loadQueryCatalogs(){"), _src("function maybeLoadCompareCatalog(){"),
          _src("function catalogRetryLater(){"), _src("function refreshQueryCatalogs(){")], """
        const msg = () => $("#q-catalog-msg").textContent;
        maybeLoadCompareCatalog(); await flush();                 // :8051 is restarting
        out.failed = {loaded: state.catalogsLoaded, profiles: state.queryCatalog.profiles, wait: timers.at(-1).ms, msg: msg()};
        tabOpen = false; let c0 = calls; timers.at(-1).fn(); await flush();   // the timer fires on another tab
        out.hidden = {calls: calls - c0, loaded: state.catalogsLoaded};
        tabOpen = true; fail = false; maybeLoadCompareCatalog(); await flush();   // the Query tab again: at once
        out.ok = {loaded: state.catalogsLoaded, profiles: Object.keys(state.queryCatalog.profiles || {}),
          retries: state.catalogRetries, msg: msg()};
        fail = true; state.catalogsLoaded = false; const waits = [];
        for (let i = 0; i <= QP_RETRY_MAX; i++) {                  // the retries run out
          const n = timers.length; maybeLoadCompareCatalog(); await flush();
          waits.push(timers.length > n ? timers.at(-1).ms : null);
        }
        out.waits = waits; out.spentMsg = msg();
        fail = false; let release; hold = new Promise(r => { release = r; });
        state.catalogsLoaded = false; state.queryCatalog.profiles = null; maybeLoadCompareCatalog();   // a load stalls
        tabOpen = false; refreshQueryCatalogs();                    // a vault switch made on another tab
        hold = null; release(); await flush(); await flush();
        out.stale = {loaded: state.catalogsLoaded, profiles: state.queryCatalog.profiles};
        tabOpen = true; c0 = calls; maybeLoadCompareCatalog(); await flush();
        out.fresh = {calls: calls - c0, loaded: state.catalogsLoaded};
    """)
    assert out["failed"]["loaded"] is False and out["failed"]["profiles"] is None
    assert out["failed"]["wait"] == 5000 and "Retrying in 5 s" in out["failed"]["msg"]
    assert out["hidden"] == {"calls": 0, "loaded": False}          # other tabs never call :8051
    assert out["ok"]["loaded"] is True and out["ok"]["profiles"] == list(PROFILES) and out["ok"]["retries"] == 0
    assert out["ok"]["msg"].startswith("Live choices loaded")
    assert out["waits"] == [5000, 10000, 20000, 40000, 60000, 60000, 60000, 60000, None]
    assert "Reload choices once :8051 is ready." in out["spentMsg"]
    assert out["stale"] == {"loaded": False, "profiles": None}     # the answer from before is dropped
    assert out["fresh"]["calls"] > 0 and out["fresh"]["loaded"] is True


@needs_node
def test_a_compare_tree_sends_the_profiles_audit_mode():
    # CompareIn carries one audit_mode for the whole tree; a branch's profile fills retrieval only
    out = _run_page("""
        const state = {queryBusy: false, qProfile: "custom", queryCatalog: {profiles}, cmpNote: "", cmpStats: null,
          cmpAudit: "", compareSelected: {model: new Set(["a", "b"]), profile: new Set(["fast", "strict"])}};
        const compareCandidates = dim => dim === "profile"
          ? [{key: "fast", id: "profile_fast", label: "profile:fast", patch: {profile: "fast"}},
             {key: "strict", id: "profile_strict", label: "profile:strict", patch: {profile: "strict"}}]
          : [{key: "a", id: "m_a", label: "A", patch: {provider: "p", model: "a"}},
             {key: "b", id: "m_b", label: "B", patch: {provider: "p", model: "b"}}];
        const compareCap = () => 3, saveQueryHistory = () => {}, setQueryBusy = () => {}, liveOutputOn = () => false;
        const cmpShowPending = () => {}, renderComparison = () => {}, qmBodyPatch = () => ({});
        let posted = null;
        async function ragCall(path, opts) { posted = JSON.parse(opts.body); return {}; }
        $("#q-text").value = "what is a bond?";
    """, [_src("function setTriState(body,id,key){"), _src("function buildQueryBody(q,retrieveOnly){"),
          _src("async function runComparison(){")], """
        const run = async (dim, mode) => {
          $("#q-compare-dim").value = dim; $("#q-compare-mode").value = mode; posted = null;
          await runComparison();
          return {audit: posted.audit_mode ?? null, profiles: posted.branches.map(b => b.profile ?? null), note: state.cmpAudit};
        };
        out.models = await run("model", "query");
        out.evidence = await run("model", "search");
        out.profiles = await run("profile", "query");
        state.qProfile = "retired"; out.retired = await run("model", "query");
        state.qProfile = "fast"; out.fast = await run("model", "query");
    """)
    assert out["models"]["audit"] == "full" and out["models"]["profiles"] == ["custom", "custom"]
    assert out["models"]["note"] == "Citation audit full for every branch's answer, from profile custom."
    assert out["evidence"] == {"audit": None, "profiles": ["custom", "custom"], "note": ""}  # nothing generated
    assert out["profiles"]["audit"] is None and out["profiles"]["profiles"] == ["fast", "strict"]
    assert out["profiles"]["note"].startswith("Profiles tree:")    # said plainly, not implied
    assert out["retired"] == {"audit": None, "profiles": [None, None], "note": ""}   # not offered: not sent
    assert out["fast"]["audit"] == "off"                            # a profile's "off" is sent as well


@needs_node
def test_the_tree_audit_and_the_retry_schedule_in_the_pure_block():
    out = _run_node("""
        out.lean = M.qpTreeAudit({lean: {top_k: 4}}, 'lean', 'model', 'query');      // no audit_mode in it
        out.notLoaded = M.qpTreeAudit(null, 'custom', 'model', 'query');
        out.none = M.qpTreeAudit(profiles, '', 'preset', 'query');
        out.preset = M.qpTreeAudit(profiles, 'strict', 'preset', 'query');
        out.delays = Array.from({length: M.QP_RETRY_MAX + 2}, (_, i) => M.qpRetryDelay(i));
    """)
    assert out["lean"] == "" and out["notLoaded"] == "" and out["none"] == "" and out["preset"] == "full"
    assert out["delays"] == [5000, 10000, 20000, 40000, 60000, 60000, 60000, 60000, None, None]


@needs_node
def test_the_echo_names_the_profile_the_server_applied():
    out = _run_node("""
        out.obj = M.qpEchoName({profile: {name: 'custom', applied: {top_k: 8}}});
        out.str = M.qpEchoName({profile: 'fast'});
        out.none = M.qpEchoName({preset: 'code'});
        out.nul = M.qpEchoName(null);
    """)
    assert out == {"obj": "custom", "str": "fast", "none": "", "nul": ""}


# ---- markup and wiring -----------------------------------------------------------------------

def test_the_profile_select_sits_in_the_query_toolbar_and_starts_on_config_default():
    top = HTML[HTML.index('<div class="q-top">'):HTML.index('<div class="q-composer">')]
    assert '<select id="q-profile"' in top
    assert '<select id="q-profile" title="' in top and '><option value="">Config default</option></select>' in top
    assert "#tab-query .q-profile-tool{flex:0 0 190px}" in HTML


def test_every_request_the_tab_makes_carries_the_profile():
    body = _fn("function buildQueryBody(q,retrieveOnly){")       # /query, /query/stream, /search
    assert "const profile=qpEffective(state.queryCatalog.profiles,state.qProfile);if(profile)body.profile=profile;" in body
    run = _fn("async function runComparison(){")                 # /compare, /compare/stream
    keys = run[run.index("const branchKeys=["):run.index("];", run.index("const branchKeys=["))]
    assert '"profile"' in keys                                     # in every branch's shared knobs
    assert 'if(dim==="profile")delete common.profile;' in run     # a profile tree names its own
    assert "branches:branches.map(c=>({id:c.id,label:c.label,...common,...c.patch}))" in run
    answer = HTML[HTML.index('const body={q,docs,include_text:900};'):HTML.index('ragCall("/answer"')]
    assert "const profile=qpEffective(state.queryCatalog.profiles,state.qProfile);" in answer   # the graph's answer
    assert "if(profile)body.profile=profile;" in answer


def test_the_server_list_loads_with_the_schema_and_the_vault_restores_its_choice():
    load = _fn("async function loadQueryCatalogs(){")
    assert "const profiles=schemaResult.value.profiles;" in load
    assert "state.queryCatalog.profiles=null;" in load             # /schema failed: not known
    assert "renderQueryPresetOptions();qpRender();" in load
    vault = _fn("async function loadActiveVault(){")
    assert "qhMigrate();qhRender();qpRestore();" in vault
    restore = _fn("function qpRestore(){")
    assert "qpRecall(localStorage,state.vaultKey)" in restore and "toast(" in restore


def test_the_effective_settings_echo_names_the_applied_profile():
    echo = _fn("function queryEcho(rt,gen){")
    assert 'qpEchoName(rt)?`profile ${qpEchoName(rt)}`:"",' in echo
    prov = _fn("function comparisonProvenance(branch){")
    assert "if(req.profile)requested.push(`profile ${req.profile}`);" in prov
    assert "if(qpEchoName(rt))effective.push(`profile ${qpEchoName(rt)}`);" in prov
