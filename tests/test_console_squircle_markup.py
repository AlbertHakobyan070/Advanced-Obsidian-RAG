"""Console corners and liquid background: the invariants a later edit could quietly break."""
import re
from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "webui" / "index.html").read_text(encoding="utf-8")
CSS = HTML[HTML.index("<style>"):HTML.index("</style>")]


def _px(name):
    return float(re.search(rf"--{name}:(\d+(?:\.\d+)?)px", CSS).group(1))


def test_every_rounded_box_is_a_squircle_and_circles_stay_round():
    assert "*,*::before,*::after{corner-shape:squircle}" in CSS
    rules = re.findall(r"[^{}]*\{[^{}]*\}", CSS)
    round_rules = [r for r in rules if re.search(r"border-radius:(50%|var\(--r-pill\))", r)]
    assert round_rules
    assert all("corner-shape:round" in r for r in round_rules), \
        [r.strip()[:80] for r in round_rules if "corner-shape:round" not in r]


def test_panel_radius_is_concentric_with_what_it_holds():
    # a panel's 18px padding + 1px border sit between its corner and its children's (--r-lg)
    pad = float(re.search(r"\.panel\{[^}]*padding:(\d+)px", CSS).group(1))
    assert re.search(r"\.panel\{[^}]*border-radius:var\(--r-xl\)", CSS)
    assert abs(_px("r-xl") - (_px("r-lg") + pad + 1)) <= 1
    assert _px("r-sm") < _px("r") < _px("r-lg") < _px("r-xl")


LIQ_JS = HTML[HTML.index("const LIQ_PEAK="):HTML.index("function liqInit(){")] if "const LIQ_PEAK=" in HTML else ""
GLSL = LIQ_JS[:LIQ_JS.index("function liqLoad(")] if LIQ_JS else ""   # the shared head and the style shaders


def test_every_background_style_brightens_by_the_peak_the_cap_tests():
    # one constant: the shaders read it as PK, liqCap tests the colours at it
    assert "const LIQ_PEAK=1.24;" in LIQ_JS
    assert "const float PK=${LIQ_PEAK.toFixed(2)};" in LIQ_JS
    assert "v*LIQ_PEAK" in LIQ_JS
    assert LIQ_JS.count("1.24") == 1, "a literal peak outside LIQ_PEAK would drift from the cap"
    # no style brightens past PK: every brightening factor is written in terms of it
    for factor in re.findall(r"c\*=[^;]*;", GLSL):
        assert "PK" in factor, factor


def test_the_style_picker_offers_exactly_the_shipped_styles_aurora_first():
    keys = re.findall(r"^\s{2}(\w+):\{label:", GLSL, re.M)
    assert keys == ["aurora", "grain", "silk", "liquid"]
    assert '<select id="liq-style"' in HTML
    picker = HTML[HTML.index('<select id="liq-style"'):]
    picker = picker[:picker.index("</select>")]
    assert re.findall(r'<option value="(\w+)"', picker) == keys
    assert 'const LIQ_DEFAULTS={style:"aurora",' in HTML   # the default for new and reset browsers
    # no GLSL pow() on a value that can go negative (undefined on some GPUs): aurora squares by hand
    assert "pow((" not in GLSL
