"""The 0.34 console additions: live answers, the model picker, the liquid background, Wada themes.

The event-stream parser and the live-text filter are one DOM-free block, so they run under node
here exactly as the page runs them. The rest pins what the page needs: the stream call goes
through authFetch (an EventSource cannot send the bearer token), a query API without
/query/stream falls back to /query, the liquid background stops for reduced motion and a hidden
tab, and every Wada theme is a complete theme whose body text stays readable on its panels and
on its liquid colours.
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

WADA = ("wada-141", "wada-149", "wada-155", "wada-189", "wada-192", "wada-232", "wada-255", "wada-340")


def _pure_block() -> str:
    start = HTML.index("/* sse:pure-begin")
    return HTML[start:HTML.index("/* sse:pure-end */", start)]


def _run_node(scenario_js: str) -> dict:
    """Run `scenario_js` with sseParser, liveVisible and liveRate in scope; it fills `out`, returned as JSON."""
    harness = textwrap.dedent("""
        const {sseParser, liveVisible, liveRate} = new Function(__BLOCK__ + "; return {sseParser, liveVisible, liveRate};")();
        const out = {};
        __SCENARIO__
        console.log(JSON.stringify(out));
    """).replace("__BLOCK__", json.dumps(_pure_block())).replace("__SCENARIO__", scenario_js)
    r = subprocess.run([NODE, "-"], input=harness, capture_output=True, text=True, encoding="utf-8",
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _theme_blocks() -> dict[str, dict[str, str]]:
    blocks = {m.group(1): dict(re.findall(r"--([\w-]+)\s*:\s*([^;]+);", m.group(2)))
              for m in re.finditer(r'^\[data-theme="([\w-]+)"\]\s*\{(.*?)^\}', HTML, re.S | re.M)}
    root = re.search(r"^:root\{(.*?)^\}", HTML, re.S | re.M).group(1)
    blocks["dark"] = dict(re.findall(r"--([\w-]+)\s*:\s*([^;]+);", root))    # Ledger dark is :root
    return blocks


def _contrast(a: str, b: str) -> float:
    """WCAG 2 contrast ratio of two #rrggbb colours."""
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(a.strip()), lum(b.strip())), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# ---- the event-stream parser, run under node ----------------------------------------

EXPECTED_EVENTS = [
    ["retrieval", '{"sources":[]}'],
    ["delta", '{"text":"Hel"}'],
    ["delta", '{"text":"lo"}'],
    ["done", '{"answer":"Hello"}'],
]


def test_the_pure_block_stays_free_of_the_dom():
    assert not re.search(r"\bdocument\b|\$\(|toast\(|\besc\(|\bstate\.", _pure_block())


@needs_node
def test_events_survive_every_chunk_split_and_every_line_ending():
    # CRLF, LF and CR endings and a keep-alive ping; the server's chunks can split anywhere,
    # also between the CR and the LF of one line ending
    out = _run_node(r"""
        const wire = 'event: retrieval\r\ndata: {"sources":[]}\r\n\r\n' +
                     ': ping\r\n\r\n' +
                     'event: delta\r\ndata: {"text":"Hel"}\r\n\r\n' +
                     'event: delta\ndata: {"text":"lo"}\n\n' +
                     'event: done\rdata: {"answer":"Hello"}\r\r';
        const run = chunks => { const got = []; const feed = sseParser((ev, d) => got.push([ev, d]));
                                chunks.forEach(feed); return got; };
        out.splits = [];
        for (let i = 0; i <= wire.length; i++) out.splits.push(run([wire.slice(0, i), wire.slice(i)]));
        out.bytewise = run([...wire]);
    """)
    assert out["bytewise"] == EXPECTED_EVENTS
    bad = [i for i, got in enumerate(out["splits"]) if got != EXPECTED_EVENTS]
    assert bad == [], f"wrong events when the stream splits at {bad[:5]}"


@needs_node
def test_data_lines_join_and_an_event_waits_for_its_blank_line():
    out = _run_node(r"""
        const got = []; const feed = sseParser((ev, d) => got.push([ev, d]));
        feed('data:line one\ndata:  two spaces\nid: 7\nretry: 100\nfoo: bar\n\n');
        feed('event: delta\ndata: {"text":"tail"}\n');
        out.before = got.slice();          // no blank line yet: the delta is not complete
        feed('\n');
        out.after = got;
    """)
    # no event name = "message"; one leading space is dropped; id, retry and unknown fields are skipped
    assert out["before"] == [["message", "line one\n two spaces"]]
    assert out["after"] == out["before"] + [["delta", '{"text":"tail"}']]


@needs_node
def test_live_text_drops_reasoning_and_the_trailing_confidence_line():
    out = _run_node(r"""
        out.v = [
          liveVisible('<think>plan the answer</think>The answer [1].'),
          liveVisible('Partial answer <think>still thinking'),
          liveVisible('Answer text.\n\n**CONFIDENCE: HIGH**'),
          liveVisible('Answer text.\nCONFIDENCE'),
          liveVisible('Confidence intervals matter.\nMore text.'),
        ];
    """)
    assert out["v"] == ["The answer [1].", "Partial answer ", "Answer text.\n", "Answer text.",
                        "Confidence intervals matter.\nMore text."]


@needs_node
def test_the_live_rate_does_not_undercount_armenian():
    # 4 characters per token holds for English; Armenian runs at far fewer characters per token,
    # so a token estimate would read low: such text is measured in characters per second
    out = _run_node("""
        out.en = liveRate('The bank verifies the customer identity before opening the account.', 2);
        out.hy = liveRate('Բանկը հաշիվ բացելուց առաջ ստուգում է հաճախորդի ինքնությունը։', 2);
        out.mixed = liveRate('KYC: Բանկը ստուգում է հաճախորդի ինքնությունը [1].', 2);
    """)
    assert out["en"]["unit"] == "tok/s" and out["en"]["approx"] is True
    assert out["en"]["value"] == round(len("The bank verifies the customer identity before opening the account.") / 4 / 2)
    assert out["hy"]["unit"] == "chars/s" and out["hy"]["approx"] is False
    assert out["hy"]["value"] == round(len("Բանկը հաշիվ բացելուց առաջ ստուգում է հաճախորդի ինքնությունը։") / 2)
    assert out["mixed"]["unit"] == "chars/s"                          # mostly Armenian letters


def test_the_live_meter_times_the_first_token_and_runs_its_clock_from_separate_starts():
    meter = HTML[HTML.index("function liveMeterHtml(live){"):HTML.index("\n}\n", HTML.index("function liveMeterHtml(live){"))]
    assert "c0=live.clock0??live.t0" in meter                         # Ask: one start, as before
    assert "liveSecs(now-c0)" in meter and "liveRate(live.text,gen)" in meter
    assert "${r.approx?\"≈ \":\"\"}" in meter                          # an estimate is marked as one


# ---- the live answer view ------------------------------------------------------------

def test_the_stream_goes_through_authfetch_and_falls_back_to_query():
    fn = HTML[HTML.index("async function runQueryLive(q,body){"):HTML.index("function liveRender(live){")]
    assert 'authFetch(state.ragApi+"/query/stream"' in fn       # the bearer token rides along
    assert '"Accept":"text/event-stream"' in fn
    assert "if(r.status===404||r.status===405)" in fn             # no /query/stream on that API
    assert "/^text\\/event-stream/i.test(" in fn                   # a reply that is not a stream
    assert '"the stream ended before its done event"' in fn        # a stream cut before done
    assert "return liveFailed(live,failure);" in fn                # an error event is terminal
    fallback = HTML[HTML.index("async function liveFallback("):HTML.index("function typeOut(q,j,why){")]
    assert 'ragCall("/query"' in fallback


def test_live_output_is_a_settings_toggle_that_defaults_on():
    assert '<input type="checkbox" id="set-live">Live output</label>' in HTML
    assert 'const LIVE_KEY="ledger-live-output";' in HTML
    assert 'function liveOutputOn(){return localStorage.getItem(LIVE_KEY)!=="0"}' in HTML   # unset = on
    assert "if(!retrieveOnly&&liveOutputOn()){await runQueryLive(q,body);return}" in HTML  # Search only is untouched


def test_the_typewriter_honours_reduced_motion_and_ends_on_a_timer():
    start = HTML.index("function typeOut(q,j,why){")
    fn = HTML[start:HTML.index("\n}\n", start)]
    assert "if(REDUCE_MOTION.matches||document.hidden)return Promise.resolve();" in fn
    assert "setTimeout(finish,total+600)" in fn          # held-back animation frames cannot strand it


# ---- the model picker (contract 2.2) --------------------------------------------------

def test_the_model_picker_stages_generation_model_through_the_writer():
    picker = HTML[HTML.index("function pvModelsHtml(p){"):HTML.index("function pvModelNote(sel){")]
    assert "data-key" not in picker        # Save reads the generation.model field, not the picker
    assert '<option value="${PV_CUSTOM}">custom model id…</option>' in picker
    assert 'class="pv-model-custom"' in picker
    assert "pv-model-bad" in picker        # a malformed models: entry is shown on its row
    choose = HTML[HTML.index("function pvChooseModel(s,name,id){"):HTML.index("function renderProviders(s){")]
    assert 'setField("generation.provider",name);' in choose
    assert 'setField("generation.model",id);' in choose


# ---- the liquid background ------------------------------------------------------------

def test_the_liquid_background_stops_when_it_should():
    assert '<canvas id="liquid-bg" aria-hidden="true">' in HTML
    assert 'const REDUCE_MOTION=matchMedia("(prefers-reduced-motion: reduce)");' in HTML
    assert 'document.addEventListener("visibilitychange",liqSync);' in HTML
    sync = HTML[HTML.index("function liqSync(){"):HTML.index("function liqTheme(){")]
    assert "const run=k>0&&!liq.set.paused&&!REDUCE_MOTION.matches&&!document.hidden;" in sync
    assert "cancelAnimationFrame(liq.raf)" in sync


def test_the_liquid_controls_are_labelled_sliders_and_a_pause():
    assert '<input type="checkbox" id="liq-paused">pause motion</label>' in HTML
    assert 'id="liq-reset"' in HTML
    for name in ("speed", "circulation", "intensity", "softness"):
        assert (f'<output id="liq-{name}-out" for="liq-{name}"></output></span>'
                f'<input type="range" class="liq-range" id="liq-{name}" min="0" max="100" step="1">') in HTML, name


# ---- the Wada themes ------------------------------------------------------------------

def test_every_wada_theme_is_a_complete_registered_dark_theme():
    blocks = _theme_blocks()
    modes = dict(re.findall(r'\{id:"([\w-]+)",label:"[^"]+"(?:,short:"[^"]*")?,mode:"(\w+)"', HTML))
    for theme in WADA:
        assert set(blocks[theme]) == set(blocks["mint-dark"]), theme   # the tokens every theme sets
        assert modes.get(theme) == "dark", theme
        number = theme.split("-")[1]                                  # named with its combination number
        assert re.search(rf'\{{id:"{theme}",label:"Wada {number} · [^"]+",short:"Wada {number}"', HTML), theme


def test_the_wada_source_and_licence_are_recorded_beside_the_themes():
    start = HTML.index("/* ————— Sanzo Wada dark themes")
    note = HTML[start:HTML.index("*/", start)]
    assert HTML.index('[data-theme="wada-141"]') > start
    assert "https://github.com/mattdesl/dictionary-of-colour-combinations" in note
    assert "Licence" in note and "MIT" in note
    assert "(MIT, © 2020 Matt DesLauriers)" in note                  # the dataset's copyright line
    for theme in WADA:                                               # beside the combinations used
        assert theme.split("-")[1] in note, theme


@pytest.mark.parametrize("theme", WADA)
def test_wada_colours_meet_wcag_aa_where_the_note_says(theme):
    t = _theme_blocks()[theme]
    for surface in ("bg", "panel", "panel-2"):
        for ink in ("ink", "ink-dim"):
            assert _contrast(t[ink], t[surface]) >= 4.5, (ink, surface)
    for colour in ("amber", "blue", "red", "green"):     # the accent, links and status colours
        assert _contrast(t[colour], t["panel-2"]) >= 4.5, colour


def test_a_full_blend_of_any_themes_liquid_keeps_body_text_readable():
    # the canvas sits behind the page: at full intensity a liquid colour is the page background
    for theme, t in _theme_blocks().items():
        for liq in ("liq-1", "liq-2", "liq-3"):
            for ink in ("ink", "ink-dim"):
                assert _contrast(t[ink], t[liq]) >= 4.5, (theme, ink, liq)
