"""Document versioning in the console (webui/index.html): the Vault tab's Versioning panel, the tree and
Documents-tab badges, and the Settings group. Pins the markup and the wiring to the /api/versions/* contract
(docs/superpowers/specs/2026-12-11-document-versioning-design.md); the badge and the plan table also run
under node.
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


def test_the_panel_markup_is_there_with_labelled_controls():
    for ident in ["ver-panel", "ver-off", "ver-on", "ver-counts", "ver-scope", "ver-indexed-only", "ver-label",
                  "ver-scan", "ver-state", "ver-pathonly", "ver-rows", "ver-plan", "ver-update", "ver-update-all",
                  "ver-allow-unknown", "ver-adopt", "ver-adopt-all", "ver-cmp-a", "ver-cmp-b", "ver-cmp",
                  "ver-keep-default", "ver-keep-save", "ver-hist", "ver-plan-out", "ver-msg"]:
        assert f'id="{ident}"' in HTML, ident
    assert "Versioning is off" in HTML and "versioning.enabled" in HTML
    for sel in ["ver-scope", "ver-state", "ver-keep-default", "ver-cmp-a", "ver-cmp-b"]:
        assert f'for="{sel}"' in HTML, sel                      # a visible label per input
    assert 'value="monitored"' in HTML and 'value="folder"' in HTML


def test_the_panel_is_inside_the_vault_tab():
    vault = HTML[HTML.index('<section id="tab-vault">'):HTML.index('<section id="tab-ocr">')]
    assert 'id="ver-panel"' in vault


def test_every_endpoint_of_the_contract_is_called():
    block = HTML[HTML.index("document versioning (manage_api"):HTML.index("/* ---------- query console")]
    for ep in ["/api/versions/status", "/api/versions/scan", "/api/versions/changes", "/api/versions/compare",
               "/api/versions/adopt", "/api/versions/plan", "/api/versions/update", "/api/versions/keep",
               "/api/versions/history?", "/api/versions/history/version?"]:
        assert ep in block, ep
    assert "confirm_embeds" in block and "all_modified" in block and "all_unknown" in block
    assert "allow_unknown" in block and "indexed_only" in block and "verify:true" in block


def test_failures_are_shown_never_swallowed():
    for name in ["verOpen", "verChanges", "verSaveKeep", "verRun", "verPlan", "verOpenHistory"]:
        body = _fn(name)
        assert "verFail(" in body, name
        assert not re.search(r"catch\s*\(\w*\)\s*\{\s*\}", body), name
    assert "verFail(\"default history depth\"" in HTML


def test_update_plans_first_and_asks_before_exceeding_the_cap():
    body = _fn("verUpdate")
    assert body.index("verPlan(") < body.index("over_cap") < body.index("uiConfirm") < body.index("confirm_embeds")
    assert "confirm=true" in body


def test_scan_follows_its_job_and_refreshes():
    assert "verFollow(r.job" in _fn("verRun")
    body = _fn("verFollow")
    assert '"/api/jobs"' in body and "verOpen()" in body and "jobLastLine" in body


def test_default_depth_goes_through_the_settings_writer():
    assert '"versioning.keep_history"' in HTML and 'api("/api/settings"' in HTML[HTML.index('$("#ver-keep-save")'):][:400]


def test_tree_documents_and_vault_tab_hooks():
    assert "f.version?" in _fn("vFileRow") and "verBadge(f.version)" in _fn("vFileRow")
    assert "d.version?verDocCell(d)" in _fn("loadDocs")
    assert 'b.dataset.tab==="vault")verOpen()' in HTML
    assert "verSetFolder(dir.dataset.path)" in HTML
    assert ".ver-keep,.ver-hist-btn" in HTML                        # a versioning control is not a row click


def test_settings_group_for_the_versioning_keys():
    assert 'data-sgroup="versioning"' in HTML and 'id="ver-fields"' in HTML
    assert 'relocateFields(restKeys(["versioning."]),"#ver-fields")' in HTML
    assert '"paths","versioning","fetch"' in HTML
    assert re.search(r'data-sgroups="[^"]*\bversioning\b', HTML)    # the shared Save bar shows there


def test_badges_use_theme_variables_only():
    css = "\n".join(re.findall(r"^\.pill\.vs-.*$", HTML, re.M))
    assert css and not re.search(r"#[0-9a-fA-F]{3,8}\b|rgb\(", css)


def test_the_inline_script_parses():
    if NODE is None:
        pytest.skip("node is not installed")
    blocks = re.findall(r"<script(?![^>]*\b(?:src|type)=)[^>]*>(.*?)</script>", HTML, re.S)
    assert blocks
    for b in blocks:
        r = subprocess.run([NODE, "--check", "--input-type=commonjs", "-"], input=b, capture_output=True,
                           text=True, encoding="utf-8", timeout=60)
        # --check on stdin is not supported everywhere: fall back to a compile-only wrapper
        if r.returncode:
            r = subprocess.run([NODE, "-e", "new Function(require('fs').readFileSync(0,'utf8'))"], input=b,
                               capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert r.returncode == 0, r.stderr


@needs_node
def test_badge_and_plan_table_render():
    src = "\n".join([
        "const esc=s=>String(s).replace(/[&<>\"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;'}[c]));",
        "const fmt=n=>typeof n==='number'?n.toLocaleString('en-US'):n;",
        re.search(r"^const verTime=.*$", HTML, re.M).group(0),
        _fn("verBadge"), _fn("verPlanHtml"),
    ])
    scenario = src + """
    const plan={files:[{source_file:"a<b>.md",keep:3,meta_only:0,reembed:[1,2],new:1,vanished:0,label_changes:["domain: x -> y"],why_not:null},
                       {source_file:"book.pdf",why_not:"PDF is detect-only"}],totals:{reembed:2},embeds:3000,over_cap:true};
    console.log(JSON.stringify({
      mod: verBadge({state:"modified",touched_since_ingest:true,basis:"recorded"}),
      evil: verBadge({state:'x"><script>'}),
      plan: verPlanHtml(plan),
    }));
    """
    r = subprocess.run([NODE, "-"], input=scenario, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    assert "vs-modified" in o["mod"] and "touched" in o["mod"]
    assert "<script>" not in o["evil"] and "vs-unknown" in o["evil"]
    assert "a&lt;b&gt;.md" in o["plan"] and "PDF is detect-only" in o["plan"]
    assert 'role="alert"' in o["plan"] and "3,000" in o["plan"]
