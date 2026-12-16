"""The console's 0.35 surfaces: the Settings left bar, the provider catalog cards, and the Query
composer's model picker, progress steps and typed placeholder.

The decisions live in the DOM-free `cmp:pure-begin` … `cmp:pure-end` block and run under node;
the rest pins the markup and wiring the page needs.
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


def _node(scenario_js: str) -> dict:
    block = HTML[HTML.index("/* cmp:pure-begin"):HTML.index("/* cmp:pure-end */")]
    harness = textwrap.dedent("""
        const M = new Function(__BLOCK__ + "; return {qmChoices, qmBodyPatch, qmRails, catMatches, catMoveKey};")();
        const out = {};
        __SCENARIO__
        console.log(JSON.stringify(out));
    """).replace("__BLOCK__", json.dumps(block)).replace("__SCENARIO__", scenario_js)
    r = subprocess.run([NODE, "-"], input=harness, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


SETTINGS = HTML[HTML.index('<section id="tab-settings">'):HTML.index("</section>", HTML.index('<section id="tab-settings">'))]
GROUPS = ("appearance", "vaults", "providers", "retrieval", "embedding", "ocr", "paths", "fetch", "experimental")


# ---- Settings: the left bar --------------------------------------------------------------------

def test_the_settings_left_bar_lists_every_group_and_each_has_a_panel():
    nav = SETTINGS[SETTINGS.index('<nav class="set-nav"'):SETTINGS.index("</nav>")]
    assert 'role="tablist"' in nav and 'aria-orientation="vertical"' in nav
    for g in GROUPS:
        assert f'data-sgroup="{g}"' in nav, g
        assert re.search(rf'<div class="panel[^"]*"[^>]*data-sgroup="{g}"', SETTINGS), g


def test_each_server_side_group_hosts_its_own_fields_and_one_save_bar_serves_them():
    for host in ('id="set-providers"', 'id="set-catalog"', 'id="gen-fields"', 'id="set-rerankers"',
                 'id="ret-fields"', 'id="set-embedding"', 'id="set-ocr"', 'id="ocr-fields"', 'id="set-fields"'):
        assert host in SETTINGS, host
    # a host next to a panel that re-renders its innerHTML, never inside it
    assert '<div id="set-ocr"></div>' in SETTINGS and '<div id="set-rerankers"></div>' in SETTINGS
    bar = SETTINGS[SETTINGS.index('<div class="set-savebar"'):]
    assert 'data-sgroups="providers retrieval embedding ocr paths versioning"' in bar[:200]
    assert 'id="set-save"' in bar and 'id="set-reload"' in bar
    load = _fn("async function loadSettings(){")
    assert '["#gen-fields","#ret-fields","#ocr-fields","#ver-fields"].forEach(h=>$(h).innerHTML="");' in load
    for call in ('relocateFields(restKeys(["generation.","canvas.augment."]),"#gen-fields");',
                 'relocateFields(restKeys(["retrieval."]),"#ret-fields");',
                 'relocateFields(restKeys(["pdf."]),"#ocr-fields");'):
        assert call in load, call


def test_the_picked_group_is_remembered_and_the_save_bar_follows_it():
    pick = _fn("function setGroupPick(g){")
    assert 'localStorage.setItem("ledger-settings-group",g)' in pick
    assert 'el.dataset.sgroups.split(" ").includes(g)' in pick
    assert "aria-selected" in pick


# ---- Settings: the provider catalog -------------------------------------------------------------

def test_the_catalog_cards_read_the_catalog_and_call_its_endpoints():
    load = _fn("async function loadCatalog(){")
    assert 'api("/api/providers/catalog")' in load
    for fn, route in (("async function catTest(", '"/api/providers/models"'),
                      ("async function catAdd(", '"/api/providers/add"'),
                      ("async function catPin(", '"/api/providers/pin"'),
                      ("async function catKey(", '"/api/providers/key"')):
        assert route in _fn(fn), fn
    assert 'id="cat-q"' in _fn("function renderCatalog(r){")
    assert "loadCatalog();" in _fn("async function loadSettings(){")


@needs_node
def test_catalog_search_matches_name_id_key_and_description():
    out = _node("""
        const p={id:"groq",label:"Groq",description:"Fast hosted open models",key:{env:"GROQ_API_KEY"}};
        out.r=["groq","GROQ_API","fast hosted","nope",""].map(q=>M.catMatches(p,q));
    """)
    assert out["r"] == [True, True, True, False, True]


@needs_node
def test_a_keyed_provider_moves_only_with_its_key_typed_again():
    # POST /api/providers/add refuses to move a provider whose key is set to another
    # base_url unless the key comes in the same request (a stored key only goes to the
    # address it was saved for). Add sends what the card's key box holds; with the box
    # empty it says so instead of sending a request that can only be refused.
    out = _node("""
        const keyed={id:"groq",key:{env:"GROQ_API_KEY",present:true}},
              unset={id:"groq",key:{env:"GROQ_API_KEY",present:false}},keyless={id:"local"};
        const moved={id:"groq",model:"m",base_url:"https://elsewhere.example/v1"},stay={id:"groq",model:"m"};
        out.r=[M.catMoveKey(moved,keyed,"sk-typed"),M.catMoveKey(moved,keyed,""),M.catMoveKey(stay,keyed,""),
               M.catMoveKey(moved,unset,""),M.catMoveKey(moved,keyless,""),M.catMoveKey(moved,undefined,"")];
    """)
    assert out["r"][0] == {"id": "groq", "model": "m", "base_url": "https://elsewhere.example/v1",
                           "api_key": "sk-typed"}
    assert out["r"][1] is None
    assert out["r"][2:] == [{"id": "groq", "model": "m"},
                            *[{"id": "groq", "model": "m", "base_url": "https://elsewhere.example/v1"}] * 3]
    add = _fn("async function catAdd(")
    assert "catMoveKey(" in add and 'keyBox.value=""' in add


# ---- Query: the composer's model picker ------------------------------------------------------------

def test_the_picker_sits_in_the_composer_and_the_toolbar_select_is_gone():
    composer = HTML[HTML.index('<div class="q-composer">'):HTML.index('<div class="q-actions">')]
    for marker in ('id="qm-pill"', 'aria-haspopup="dialog"', 'id="qm-pop"', 'role="dialog"', 'id="qm-rail"',
                   'id="qm-q"', 'id="qm-list"', 'role="listbox"', 'id="qm-effort"', 'id="q-model-save"',
                   'id="q-model-now"'):
        assert marker in composer, marker
    top = HTML[HTML.index('<div class="q-top">'):HTML.index('<div class="q-composer">')]
    assert '<select id="q-model"' not in top and 'id="q-model-msg"' in top


@needs_node
def test_rails_group_the_choices_by_provider_running_first():
    out = _node("""
        const providers=[{name:"freellmapi",label:"FreeLLMAPI",model:"auto",available:true,efforts:[]},
          {name:"claude",label:"Claude",model:"claude-opus-5-5",available:false,key_present:false,
           api_key_env:"ANTHROPIC_API_KEY",efforts:["low","high"]}];
        const options={dimensions:{model:{branches:[{provider:"claude",model:"claude-haiku-5-5",
          label:"Haiku",available:false,unavailable_reason:"no key",efforts:[]}]}}};
        const c=M.qmChoices(providers,options,{backend:"freellmapi",model:"auto",efforts:[]});
        out.c=c; out.rails=M.qmRails(c,providers);
    """)
    assert [r["provider"] for r in out["rails"]] == ["freellmapi", "claude"]
    assert out["rails"][1]["label"] == "Claude" and len(out["rails"][1]["choices"]) == 2
    assert out["c"][1]["efforts"] == ["low", "high"] and out["c"][2]["efforts"] == []


@needs_node
def test_a_pick_sends_provider_model_and_effort_only_when_they_differ():
    out = _node("""
        const active={backend:"claude",model:"claude-opus-5-5"};
        out.none=M.qmBodyPatch(null,active);
        out.same=M.qmBodyPatch({provider:"claude",model:"claude-opus-5-5"},active);
        out.effort=M.qmBodyPatch({provider:"claude",model:"claude-opus-5-5",effort:"max"},active);
        out.other=M.qmBodyPatch({provider:"groq",model:"openai/gpt-oss-20b",effort:"low"},active);
    """)
    assert out == {"none": {}, "same": {}, "effort": {"effort": "max"},
                   "other": {"provider": "groq", "model": "openai/gpt-oss-20b", "effort": "low"}}


def test_ask_sends_the_pick_and_search_does_not():
    body = _fn("function buildQueryBody(q,retrieveOnly){")
    assert "if(!retrieveOnly)Object.assign(body,qmBodyPatch(state.qPick,state.queryProviderActive));" in body
    # a preset/profile/reranker tree answers with the picked model too; a Models tree names its own
    tree = _fn("async function runComparison(){")
    assert 'if(dim!=="model")["provider","model"].forEach(k=>{if(k in base)common[k]=base[k]});' in tree


def test_the_picker_keyboard_and_dismissal():
    js = _fn("function qmWire(){")
    for needle in ('"ArrowDown"', '"ArrowUp"', '"Home"', '"End"', '"Escape"', '"Enter"'):
        assert needle in js, needle
    assert 'localStorage.setItem("ledger-qpick"' in _fn("function qmPick(c,effort){")


def test_an_unusable_model_points_to_its_settings_card():
    assert 'openSettingsProvider(c.provider)' in _fn("function qmRenderList(){")
    open_ = _fn("function openSettingsProvider(id){")
    assert 'setGroupPick("providers")' in open_ and '[data-cat="' in open_


# ---- Query: live progress steps and the typed placeholder --------------------------------------

def test_the_live_answer_asks_for_stages_and_draws_the_steps():
    live = _fn("async function runQueryLive(q,body){")
    assert "body={...body,progress:true};" in live
    assert 'ev!=="stage"' in live and 'qStep("check")' in live and 'qStep("write")' in live
    assert 'qStep("retrieve")' in live
    assert 'id="q-steps"' in HTML and 'aria-live="polite"' in HTML[HTML.index('id="q-steps"') - 200:HTML.index('id="q-steps"') + 200]


def test_the_placeholder_types_past_questions_and_stops_for_the_user():
    js = _fn("function qPlaceholderTick(){")
    assert "qhLoad()" in _fn("function qPlaceholderExamples(){")
    assert 'document.activeElement===ta' in js and "ta.value" in js
    assert "prefers-reduced-motion" in _fn("function qPlaceholderStart(){")
    ready = _fn("function qReadySync(){")
    assert '$("#q-ask").classList.toggle("ready",' in ready
