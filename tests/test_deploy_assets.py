"""The deployment assets under deploy/ -- checked statically, without Docker.

What these guard is not "does it build" (docker-build.yml does that, by hand) but the properties
that rot silently:

  * the container config is GENERATED, and the generator must keep working as
    config.example.yaml changes -- including the failure it used to miss, a loopback
    URL with no rewrite (the EmbeddingGemma sidecar URLs shipped pointing at the
    container itself);
  * every image is pinned, every image we build runs as a numeric non-root user, and
    no compose service can publish a port beyond 127.0.0.1;
  * the build contexts keep the corpus and secrets out;
  * the Kubernetes manifests render, every field name is one the API accepts, every
    container has probes and resource limits, and no Secret carries a value.

Rendering needs `kubectl` (it embeds kustomize); without it those tests skip rather
than pretend. Field names are checked offline against the typed models in the
`kubernetes` client, so no cluster and no kubeconform is needed.
"""
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.profiles import DEFAULT_PROFILES

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
DOCKER = DEPLOY / "docker"
K8S = DEPLOY / "k8s"

pytestmark = pytest.mark.skipif(not DOCKER.is_dir(), reason="no deploy/ in this checkout")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def generator():
    return _load(DOCKER / "make_docker_config.py", "make_docker_config")


# ---------------------------------------------------------------------------
# The config generator
# ---------------------------------------------------------------------------

def _generate(generator, tmp_path: Path, text: str | None = None) -> dict:
    src = tmp_path / "in.yaml"
    src.write_text(text if text is not None else (ROOT / "config.example.yaml").read_text(encoding="utf-8"),
                   encoding="utf-8")
    out = tmp_path / "out.yaml"
    assert generator.main(["x", str(src), str(out)]) == 0
    return yaml.safe_load(out.read_text(encoding="utf-8"))


def test_the_example_config_generates_a_container_config(generator, tmp_path):
    tree = _generate(generator, tmp_path)
    # Service names, not loopback: localhost inside the container is the container.
    assert tree["embedding"]["providers"]["eg2"]["base_url"] == "http://embed:8104/v1"
    assert tree["embedding"]["providers"]["eg2_l512"]["base_url"] == "http://embed-l512:8105/v1"
    assert tree["pdf"]["paddle_ocr"]["base_url"] == "http://paddleocr:8103"
    assert tree["paths"]["chroma_dir"] == "/rag_data/chroma_db"
    assert tree["knowledge_map"]["staging_dir"] == "/rag_data/canvas_maps/staging"
    # A top-level block no rewrite touches still arrives whole (0.33's profiles).
    assert tree["profiles"] == DEFAULT_PROFILES


def test_the_container_config_has_one_code_section(generator, tmp_path):
    """Appending the full code: block after the example's short one left two
    code.output_file lines, and the vault switch refused to rewrite either."""
    _generate(generator, tmp_path)
    text = (tmp_path / "out.yaml").read_text(encoding="utf-8")
    assert len(re.findall(r"(?m)^code:", text)) == 1
    tree = yaml.safe_load(text)
    assert tree["code"]["output_file"] == "data/code_chunks.jsonl"
    assert tree["code"]["skip_roots"] == []


def test_a_repeated_top_level_section_fails_the_build(generator, tmp_path):
    text = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="repeats top-level"):
        _generate(generator, tmp_path, text + "\ngraph:\n  enabled: false\n")


def test_the_example_config_names_no_machine_path():
    """The example ships to every install, and the release sanitizer rewrites a
    machine path in it, which moves the generator's anchor out from under it."""
    text = (ROOT / "config.example.yaml").read_text(encoding="utf-8-sig")
    assert not re.findall(r'"[A-Za-z]:[\\/][^"]*"', text)


def test_a_new_loopback_url_with_no_rewrite_fails_the_build(generator, tmp_path):
    """The anchors only catch a CHANGED line. A NEW local URL has no anchor and used
    to ship unreachable; the loopback sweep is what stops it."""
    text = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    text += '\nnew_sidecar:\n  base_url: "http://127.0.0.1:9999/v1"\n'
    with pytest.raises(SystemExit, match="loopback"):
        _generate(generator, tmp_path, text)


def test_a_drifted_anchor_fails_loudly(generator, tmp_path):
    text = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="expected 1 occurrence"):
        _generate(generator, tmp_path, text.replace('chroma_dir: "data/chroma_db"', 'chroma_dir: "elsewhere"'))


def test_the_personal_generator_runs_on_the_live_config(tmp_path):
    personal = DEPLOY / "package" / "make_personal_config.py"
    if not personal.is_file():
        pytest.skip("deploy/package is the author's own packaging; not in the public release")
    if not (ROOT / "config.yaml").is_file():
        pytest.skip("no live config.yaml in this checkout")
    mod = _load(personal, "make_personal_config")
    out = tmp_path / "personal.yaml"
    assert mod.main(["x", str(ROOT / "config.yaml"), str(out)]) == 0


# retrieval.generated_mode's value, read from the raw line as the personal generator
# reads it: quoted or bare, because YAML reads a bare off as false.
_MODE_LINE = r"(?m)^(  generated_mode:)[ \t]+(\S+).*$"


def _live_config_text() -> str:
    if not (DEPLOY / "package" / "make_personal_config.py").is_file():
        pytest.skip("deploy/package is the author's own packaging; not in the public release")
    if not (ROOT / "config.yaml").is_file():
        pytest.skip("no live config.yaml in this checkout")
    return (ROOT / "config.yaml").read_text(encoding="utf-8")


def _personal(tmp_path: Path, text: str, *flags: str) -> str:
    src = tmp_path / "config.yaml"
    src.write_text(text, encoding="utf-8")
    out = tmp_path / "personal.yaml"
    mod = _load(DEPLOY / "package" / "make_personal_config.py", "make_personal_config")
    assert mod.main(["x", *flags, str(src), str(out)]) == 0
    return out.read_text(encoding="utf-8")


def _with_line(key_re: str, line: str) -> str:
    """The live config with the first line matching `key_re` replaced by `line`."""
    live, hits = re.subn(rf"(?m)^{key_re}.*$", lambda m: line, _live_config_text(), count=1)
    assert hits == 1
    return live


# The `claude` provider entry --mac-demo needs, as config.example.yaml defines it.
_CLAUDE_ENTRY = """\
  claude:
    label: "Claude (Anthropic API)"
    kind: anthropic
    base_url: "https://api.anthropic.com"
    model: "claude-opus-5-5"
    api_key_env: ANTHROPIC_API_KEY
    thinking_headroom: 8000
    models:
      - {id: claude-haiku-5-5, label: "Claude Haiku 5.5"}
      - {id: claude-sonnet-5-5, label: "Claude Sonnet 5.5"}
      - {id: claude-opus-5-5, label: "Claude Opus 5.5"}
      - {id: claude-fable-5-2, label: "Claude Fable 5.2"}"""


def _with_claude(text: str, *, entry: bool = True, effort: bool = True) -> str:
    """`text` with (or without) the `claude` provider entry and the generation.effort
    line --mac-demo needs, whatever the checkout's config.yaml holds: its own are
    dropped first."""
    text = re.sub(r"(?m)^  claude:.*\n(?:(?: {4}.*| *#.*| *)\n)*", "", text, count=1)
    text = re.sub(r"(?m)^(generation:.*\n(?:(?:[ #].*)?\n)*?)  effort:.*\n", r"\1", text, count=1)
    if entry:
        text = re.sub(r"(?m)^providers:.*$", lambda m: m.group(0) + "\n" + _CLAUDE_ENTRY, text, count=1)
    if effort:
        text = re.sub(r"(?m)^generation:.*$", lambda m: m.group(0) + "\n  effort: null", text, count=1)
    return text


@pytest.mark.parametrize("value", ['"data/canvas_maps/staging"', "data/canvas_maps/staging",
                                   '"<runtime-dir>/canvas_maps/staging"  # old anchor'])
def test_the_staging_dir_lands_on_the_volume_whatever_the_pc_holds(tmp_path, value):
    """The anchor matched one spelling of the PC's value, so the PC moving it to
    data/canvas_maps/staging broke every Mac build."""
    out = _personal(tmp_path, _with_line("  staging_dir:", "  staging_dir: " + value))
    assert yaml.safe_load(out)["knowledge_map"]["staging_dir"] == "/rag_data/canvas_maps/staging"


@pytest.mark.parametrize("hype", ["true", "false"])
def test_mac_demo_activates_eg2_and_turns_hype_off(tmp_path, hype):
    live = _with_line("    enabled:.*\n    collection: \"hype_questions\"",
                      f'    enabled: {hype}\n    collection: "hype_questions"')
    plain = yaml.safe_load(_personal(tmp_path, live))
    demo = yaml.safe_load(_personal(tmp_path, _with_claude(live), "--mac-demo"))
    assert (demo["embedding"]["provider"], demo["paths"]["collection_name"]) == ("eg2", "obsidian_vault_eg2_l1024")
    assert demo["retrieval"]["hype"]["enabled"] is False
    assert demo["retrieval"]["warm_on_boot"] is True
    assert demo["embedding"]["providers"]["eg2"]["base_url"] == "http://embed:8104/v1"
    # Without the flag the PC's own choice ships unchanged.
    src = yaml.safe_load(live)
    assert plain["embedding"]["provider"] == src["embedding"]["provider"]
    assert plain["retrieval"]["hype"]["enabled"] == src["retrieval"]["hype"]["enabled"]


def test_mac_demo_reads_eval_sets_from_the_data_volume(tmp_path):
    """/app/eval/sets is inside the image, so every refresh emptied the Mac's Eval tab;
    /app/data is the Mac's ~/RAG/noetrix/data, which survives a recreate."""
    demo = yaml.safe_load(_personal(tmp_path, _with_claude(_live_config_text()), "--mac-demo"))
    assert demo["eval"]["sets_dir"] == "data/eval_sets"


def test_mac_demo_maps_with_claude_and_the_map_config_still_loads(tmp_path):
    """Knowledge maps on the Mac: every role on Claude at effort low, Claude-only
    fallbacks (no freellmapi left), other role keys kept, and the harness accepts it
    (reverify shares no model with verify)."""
    from src.knowledge_map.config import load_km_config
    from src.utils.config_loader import Config
    live = _with_claude(_live_config_text())
    demo = yaml.safe_load(_personal(tmp_path, live, "--mac-demo"))
    km, src = demo["knowledge_map"], yaml.safe_load(live)["knowledge_map"]
    for role in ("classify", "extract", "link", "verify", "reverify"):
        assert km[role]["provider"] == "claude" and km[role]["effort"] == "low"
        assert km[role]["max_tokens"] == src[role]["max_tokens"]
        assert all(f["provider"] == "claude" for f in km[role]["fallbacks"])
    assert km["extract"]["max_unit_chars"] == src["extract"]["max_unit_chars"]
    assert km["reverify"]["fallbacks"] == [] and km["extract"]["model"] == "claude-sonnet-5-5"
    demo["parser"]["vault_path"] = str(tmp_path / "vault")
    demo["knowledge_map"]["staging_dir"] = str(tmp_path / "staging")
    kcfg = load_km_config(Config(demo, tmp_path))
    assert kcfg.roles["verify"].model == "claude-sonnet-5-5"


def test_mac_demo_refuses_an_eg2_entry_its_sidecar_would_reject(tmp_path):
    """The demo sidecar truncates at 1024 tokens, and the client refuses a sidecar whose
    cap differs from the entry's: fail on the PC, not on every query on the Mac."""
    live = _with_claude(_live_config_text())
    eg2 = live.index("    eg2:\n")
    head, tail = live[:eg2], live[eg2:]
    tail, hits = re.subn(r"(?m)^      max_seq_length: 1024", "      max_seq_length: 512", tail, count=1)
    assert hits == 1
    with pytest.raises(SystemExit, match="max_seq_length"):
        _personal(tmp_path, head + tail, "--mac-demo")


def test_mac_demo_adds_the_mac_profiles_and_the_server_accepts_them(tmp_path):
    """The Mac-only profiles ship with every generated config (a refresh used to drop
    hand edits), the PC's own profiles stay as they are, and :8051's own check accepts
    the result: a bad profile value stops it at boot."""
    live = _with_claude(_live_config_text())
    mod = _load(DEPLOY / "package" / "make_personal_config.py", "make_personal_config")
    demo = yaml.safe_load(_personal(tmp_path, live, "--mac-demo"))
    pc = yaml.safe_load(live)["profiles"]
    assert {k: demo["profiles"][k] for k in pc} == pc
    assert {k: demo["profiles"][k] for k in mod.MAC_DEMO_PROFILES} == mod.MAC_DEMO_PROFILES
    assert yaml.safe_load(_personal(tmp_path, live))["profiles"] == pc          # PC builds: no Mac profiles
    # CI's `manifests` job installs only pytest, pyyaml, kubernetes and python-dotenv;
    # the server's own check needs the app's dependencies (the `pytest` job has them).
    pytest.importorskip("fastapi", reason="the app's dependencies are not installed")
    import serve_api
    assert set(serve_api.checked_profiles(demo)) == set(pc) | set(mod.MAC_DEMO_PROFILES)


def test_mac_demo_refuses_a_profile_the_pc_already_defines(tmp_path):
    live = _with_line("  strict:", "  strict:   {rerank_pool: 0, audit_mode: full}\n  custom: {top_k: 3}")
    with pytest.raises(SystemExit, match="already defines"):
        _personal(tmp_path, _with_claude(live), "--mac-demo")


@pytest.mark.parametrize("running, refused", [
    ('"${RAG_HOST_HOME}/DS/DS_AUA_Toolkit"', False),          # as generated
    ('"/Users/mac-user/DS/ds_aua_toolkit/"', False),        # as the console writes it back
    ('"/Users/mac-user/DS/DS_AUA_Toolkit/00 – AUA_DS/Current Courses/Custom"', True),
])
def test_mac_demo_refuses_to_replace_another_active_vault(tmp_path, running, refused):
    """The console keeps the active vault's settings in config.docker.yaml until a switch
    away saves them in the registry: replacing the file while another vault is active
    would lose them, so the push refuses and writes nothing."""
    live = _with_claude(_live_config_text())
    mine = re.sub(r"(?m)^  vault_path: .*$", lambda m: "  vault_path: " + running,
                  _personal(tmp_path, live, "--mac-demo"), count=1)
    (tmp_path / "running.yaml").write_text(mine, encoding="utf-8")
    flags = ("--mac-demo", "--running", str(tmp_path / "running.yaml"), "--home", "/Users/mac-user")
    (tmp_path / "personal.yaml").unlink()
    if refused:
        with pytest.raises(SystemExit, match="active vault"):
            _personal(tmp_path, live, *flags)
        assert not (tmp_path / "personal.yaml").exists()
    else:
        assert yaml.safe_load(_personal(tmp_path, live, *flags))["parser"]["vault_path"] == "${RAG_HOST_HOME}/DS/DS_AUA_Toolkit"


def test_mac_demo_answers_with_claude_and_reranks_on_the_mac(tmp_path):
    """The demo's answers come from Claude (FreeLLMAPI's rotating free models are weak on
    Armenian), with /compare's whole model tree; rerank: http goes to the reranker the
    Mac runs natively. A PC build keeps the PC's own generation settings."""
    live = _with_claude(_live_config_text())
    mod = _load(DEPLOY / "package" / "make_personal_config.py", "make_personal_config")
    demo = yaml.safe_load(_personal(tmp_path, live, "--mac-demo"))
    keys = ("provider", "model", "effort")
    assert tuple(demo["generation"][k] for k in keys) == ("claude", "claude-opus-5-5", "low")
    assert set(mod.MAC_DEMO_CLAUDE_MODELS) <= {m["id"] for m in demo["providers"]["claude"]["models"]}
    assert demo["retrieval"]["rerank_http"]["base_url"] == "http://host.docker.internal:8105/v1"
    pc, plain = yaml.safe_load(live), yaml.safe_load(_personal(tmp_path, live))
    # The answer's budget stays the PC's; the entry's thinking_headroom comes on top of it.
    assert demo["generation"]["max_tokens"] == pc["generation"]["max_tokens"]
    assert demo["providers"]["claude"]["thinking_headroom"] == pc["providers"]["claude"]["thinking_headroom"]
    assert {k: plain["generation"][k] for k in keys} == {k: pc["generation"][k] for k in keys}


@pytest.mark.parametrize("entry, effort, drop, why", [
    (False, True, None, "providers.claude.kind is None"),
    (True, True, r" {6}- \{id: claude-haiku-5-5,.*", r"models lacks \['claude-haiku-5-5'\]"),
    (True, True, r" {4}thinking_headroom: 8000", "thinking_headroom is None"),
    (True, False, None, "generation has no effort line"),
], ids=["no-entry", "no-haiku", "no-headroom", "no-effort"])
def test_mac_demo_refuses_a_live_config_it_cannot_answer_with(tmp_path, entry, effort, drop, why):
    """Without the claude entry every demo answer fails, without its thinking_headroom
    Opus's thinking eats the answer's budget, and without its models /compare's tree is
    empty: fail on the PC and write nothing. A PC build does not need the entry."""
    live = _with_claude(_live_config_text(), entry=entry, effort=effort)
    if drop:
        live, hits = re.subn(rf"(?m)^{drop}\n", "", live)
        assert hits == 1
    with pytest.raises(SystemExit, match=why):
        _personal(tmp_path, live, "--mac-demo")
    assert not (tmp_path / "personal.yaml").exists()
    _personal(tmp_path, live)


def _with_mode_line(line: str) -> str:
    """The live config with its generated_mode line replaced by `line`, verbatim."""
    live = re.sub(_MODE_LINE, lambda m: line, _live_config_text(), count=1)
    assert line in live.splitlines()                             # the input really holds it
    return live


@pytest.mark.parametrize("tail", [' "off"', " off", " route", " drop", '  "off"'],
                         ids=["quoted-off", "bare-off", "route", "drop", "two-spaces"])
def test_bundles_stay_on_drop(tmp_path, tail):
    """A bundle never ships off or route (spec §6, S2 bundles), whatever the PC runs:
    quoted "off" is the live line, a bare off parses as false, and drop needs no rewrite."""
    out = _personal(tmp_path, _with_mode_line("  generated_mode:" + tail))
    assert yaml.safe_load(out)["retrieval"]["generated_mode"] == "drop"


def test_a_quoted_drop_is_left_alone_and_ships_drop(tmp_path):
    line = '  generated_mode: "drop"'
    out = _personal(tmp_path, _with_mode_line(line))
    assert line in out.splitlines() and yaml.safe_load(out)["retrieval"]["generated_mode"] == "drop"


def test_a_tab_after_the_colon_fails_before_anything_ships(tmp_path):
    """PyYAML, which the service loads config.yaml with too, refuses a tab after the
    colon, so no live config can carry one: the generator fails on it and writes nothing."""
    with pytest.raises(yaml.YAMLError):
        _personal(tmp_path, _with_mode_line('  generated_mode:\t"off"'))
    assert not (tmp_path / "personal.yaml").exists()


def test_a_mode_spelling_the_rewrite_cannot_match_fails_the_build(tmp_path):
    live = _with_mode_line('  "generated_mode": "off"')         # valid YAML; not the anchored spelling
    assert yaml.safe_load(live)["retrieval"]["generated_mode"] == "off"
    with pytest.raises(SystemExit, match="retrieval.generated_mode"):
        _personal(tmp_path, live)


def test_a_live_config_without_the_mode_key_needs_no_rewrite(tmp_path):
    live = re.sub(_MODE_LINE + r"\n", "", _live_config_text(), count=1)
    assert re.search(_MODE_LINE, live) is None
    assert "generated_mode" not in yaml.safe_load(_personal(tmp_path, live))["retrieval"]   # missing = drop


@pytest.mark.parametrize("mode", ['"off"', "route"])
def test_the_docker_config_is_on_drop(generator, tmp_path, mode):
    assert _generate(generator, tmp_path)["retrieval"]["generated_mode"] == "drop"
    text = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    text, hits = re.subn(_MODE_LINE, rf"\1 {mode}", text, count=1)
    assert hits == 1
    with pytest.raises(SystemExit, match="retrieval.generated_mode"):    # an example that drifts fails the build
        _generate(generator, tmp_path, text)


# ---------------------------------------------------------------------------
# Images and compose
# ---------------------------------------------------------------------------

def _images(path: Path):
    """Every `image:` in a compose file, with the service it belongs to."""
    tree = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [(name, svc["image"]) for name, svc in tree["services"].items() if "image" in svc]


def _pinned(ref: str) -> bool:
    ref = re.sub(r"\$\{[^}]*:-([^}]*)\}", r"\1", ref)       # ${VAR:-default} -> default
    if "@sha256:" in ref:
        return True
    tag = ref.rsplit(":", 1)[1] if ":" in ref.rsplit("/", 1)[-1] else "latest"
    return tag != "latest"


COMPOSE_FILES = [DOCKER / "docker-compose.yml", DOCKER / "docker-compose.gpu.yml"]


@pytest.mark.parametrize("path", COMPOSE_FILES, ids=lambda p: p.name)
def test_compose_images_are_pinned_and_ports_stay_on_loopback(path):
    for service, ref in _images(path):
        assert _pinned(ref), f"{path.name}: {service} uses an unpinned image {ref!r}"
    tree = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name, svc in tree["services"].items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{path.name}: {name} publishes {port!r} beyond loopback"


def test_compose_has_no_secret_values_and_demands_the_ones_it_needs():
    text = (DOCKER / "docker-compose.yml").read_text(encoding="utf-8")
    assert re.search(r"sk-[A-Za-z0-9_\-]{16,}|hf_[A-Za-z0-9]{20,}", text) is None
    assert "ENCRYPTION_KEY:?" in text and "RAG_HOST_HOME:?" in text   # fail at `up`, not later
    services = yaml.safe_load(text)["services"]
    # The proxy gets ONLY the variables it needs, not every provider key in .env.
    assert all("env_file" not in svc for svc in services.values())


def test_the_api_token_is_optional_everywhere_it_is_passed():
    """RAG_API_TOKEN is optional: an unset one must not fail `docker compose up`, and
    every place a deployment takes it from names it."""
    rag = yaml.safe_load((DOCKER / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["rag"]
    assert rag["environment"]["RAG_API_TOKEN"] == "${RAG_API_TOKEN:-}"
    assert '# RAG_API_TOKEN: ""' in (K8S / "base" / "secret.template.yaml").read_text(encoding="utf-8")
    for example in (ROOT / ".env.example", DOCKER / ".env.example"):
        assert re.search(r"(?m)^RAG_API_TOKEN=$", example.read_text(encoding="utf-8")), example


def _sh():
    found = shutil.which("sh")
    if found:
        return found
    git = shutil.which("git")                                        # Git for Windows ships its own
    cand = Path(git).resolve().parents[1] / "bin" / "sh.exe" if git else None
    return str(cand) if cand and cand.is_file() else None


@pytest.mark.skipif(_sh() is None, reason="no POSIX shell")
@pytest.mark.parametrize("token", ["", "s3cret"])
def test_the_live_probe_sends_the_token_to_the_console_only_when_one_is_set(tmp_path, token):
    """/health is exempt from the token and /docs is not, so `healthcheck.sh live`
    must carry it on the console probe when RAG_API_TOKEN is set, and never otherwise."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "curl").write_text('#!/bin/sh\necho "$*" >> "$FAKE_LOG"\n', encoding="utf-8", newline="\n")
    (bin_dir / "curl").chmod(0o755)
    log = tmp_path / "curl.log"
    env = {**os.environ, "FAKE_LOG": log.as_posix(), "RAG_API_TOKEN": token}
    # The stand-in goes first INSIDE the shell: Git for Windows' sh puts its own
    # /usr/bin (with a real curl) ahead of the PATH it inherits.
    done = subprocess.run([_sh(), "-c", 'PATH="$PWD/bin:$PATH"; export PATH; exec sh "$0" live',
                           (DOCKER / "healthcheck.sh").as_posix()],
                          cwd=tmp_path, capture_output=True, text=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr
    health, docs = log.read_text(encoding="utf-8").splitlines()
    assert health.endswith("/health") and "Authorization" not in health
    assert docs.endswith("/docs")
    assert ("Authorization: Bearer s3cret" in docs) is bool(token)


@pytest.mark.skipif(_sh() is None, reason="no POSIX shell")
@pytest.mark.parametrize("serve_only,alive", [("true", True), ("false", False)])
def test_the_live_probe_misses_no_console_that_is_off_on_purpose(tmp_path, serve_only, alive):
    """Under security.serve_only the console does not start, and /health says so. Without it a
    console that does not answer is still a container to restart."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "curl").write_text(
        '#!/bin/sh\ncase "$*" in\n'
        f'  *"/health") printf %s \'{{"ready":false,"serve_only":{serve_only}}}\' ;;\n'
        '  *) exit 7 ;;\nesac\n', encoding="utf-8", newline="\n")
    (bin_dir / "curl").chmod(0o755)
    done = subprocess.run([_sh(), "-c", 'PATH="$PWD/bin:$PATH"; export PATH; exec sh "$0" live',
                           (DOCKER / "healthcheck.sh").as_posix()],
                          cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert (done.returncode == 0) is alive, done.stderr


DOCKERFILES = [DOCKER / "Dockerfile", ROOT / "ocr-sidecar" / "Dockerfile",
               ROOT / "ocr-sidecar" / "Dockerfile.gpu", ROOT / "embed-sidecar" / "Dockerfile",
               ROOT / "embed-sidecar" / "Dockerfile.cpu"]


def test_the_cpu_sidecar_pins_the_stack_that_built_the_eg2_vectors():
    """The CPU sidecar embeds queries against vectors the GPU stack wrote: a GPU bump
    without the CPU file would move the query space away from the stored one."""
    def pins(name):
        text = (ROOT / "embed-sidecar" / name).read_text(encoding="utf-8")
        return dict(re.findall(r"(?m)^([A-Za-z][\w.-]*)==([^+\s]+)", text))     # +cu126 / +cpu dropped
    gpu, cpu = pins("requirements.txt"), pins("requirements-cpu.txt")
    assert gpu and {k: cpu.get(k) for k in gpu} == gpu


def test_the_mac_demo_compose_serves_eg2_where_the_demo_config_points():
    """docker-compose.mac.yml's CPU sidecar and make_personal_config.py --mac-demo must
    agree: the client refuses a sidecar whose cap differs from the entry's, and the
    entry's base_url names the service and its port."""
    mac = DEPLOY / "package" / "docker-compose.mac.yml"
    if not mac.is_file():
        pytest.skip("deploy/package is the author's own packaging; not in the public release")
    tree = yaml.safe_load(mac.read_text(encoding="utf-8"))
    want = _load(DEPLOY / "package" / "make_personal_config.py", "make_personal_config").MAC_DEMO_EXPECT
    env = tree["services"]["embed"]["environment"]
    assert int(env["EMBED_MAX_SEQ_LENGTH"]) == want["embedding.providers.eg2.max_seq_length"]
    assert f"http://embed:{env['EMBED_PORT']}/v1" == want["embedding.providers.eg2.base_url"]
    assert env["HF_HUB_OFFLINE"] == "1"                     # gated model, no token on the Mac
    assert tree["name"] == "rag-docker-bundle"               # keeps the 0.29.1 bundle's volumes
    assert tree["services"]["rag"]["depends_on"]["embed"]["condition"] == "service_healthy"
    for name, svc in tree["services"].items():
        assert "image" not in svc or _pinned(svc["image"]), name
        assert all(str(p).startswith("127.0.0.1:") for p in svc.get("ports", [])), name
    allow = (ROOT / "embed-sidecar" / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "!requirements-cpu.txt" in allow                  # Dockerfile.cpu COPYs it
    # The refresh retags :next to what this file runs, so the two must name the same tags.
    script = (DEPLOY / "package" / "mac_refresh.sh").read_text(encoding="utf-8")
    default = lambda ref: re.sub(r"\$\{[^}]*:-([^}]*)\}", r"\1", ref)       # noqa: E731
    assert dict(re.findall(r"(?m)^(rag_img|embed_img)=(\S+)$", script)) == {
        "rag_img": default(tree["services"]["rag"]["image"]),
        "embed_img": default(tree["services"]["embed"]["image"])}


def test_the_documented_embed_containers_serve_the_cap_the_eg2_entry_declares():
    """The server's own default is 512 and the client refuses a server whose cap is not
    the entry's, so a documented run line without the variable starts a container that
    the shipped eg2 entry cannot use."""
    cap = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))[
        "embedding"]["providers"]["eg2"]["max_seq_length"]
    seen = 0
    for name in ("README.md", "Dockerfile", "Dockerfile.cpu"):
        text = (ROOT / "embed-sidecar" / name).read_text(encoding="utf-8")
        text = re.sub(r"\\\n#? *", "", text)                      # join continued lines
        for ln in re.findall(r"(?m)^#? *docker run .*$", text):
            assert f"-e EMBED_MAX_SEQ_LENGTH={cap} " in ln, f"{name}: {ln}"
            seen += 1
    assert seen == 4


def test_the_reranker_takes_a_pair_as_long_as_its_context():
    """llama-server scores a query and a document in one physical batch, 512 tokens unless
    told otherwise, and answers HTTP 500 to a longer pair; a full-size chunk is longer."""
    args = yaml.safe_load((DOCKER / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["rerank"]["command"]
    args = re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", args).split()
    k8s = next(d for d in yaml.safe_load_all((K8S / "components" / "rerank" / "rerank.yaml").read_text(encoding="utf-8"))
               if d["kind"] == "Deployment")["spec"]["template"]["spec"]["containers"][0]["args"]
    for where, argv in (("compose", args), ("kubernetes", k8s)):
        ctx, batch, ubatch = (argv[argv.index(f) + 1] if f in argv else None for f in ("-c", "-b", "-ub"))
        assert ctx and batch == ubatch == ctx, f"{where}: -c {ctx} -b {batch} -ub {ubatch}"
        # one pair at a time: four at once went over the Kubernetes memory limit
        assert "-np" in argv and argv[argv.index("-np") + 1] == "1", where


def _bash():
    """A real bash: on Windows Git for Windows' one, never WSL's System32 launcher."""
    found = shutil.which("bash")
    if found and "system32" not in found.lower():
        return found
    git = shutil.which("git")                                         # <git>/cmd or <git>/mingw64/bin
    cands = [Path(git).resolve().parents[n] / "bin" / "bash.exe" for n in (1, 2)] if git else []
    return next((str(c) for c in cands if c.is_file()), None)


@pytest.mark.skipif(_bash() is None, reason="no bash")
@pytest.mark.parametrize("case", ["ok", "build_fails", "embed_build_fails", "cut_stream", "locked", "no_good_record",
                                  "no_containers", "slow_start", "up_fails", "not_warm", "query_fails", "no_sources",
                                  "health_refused", "query_refused"])
def test_the_mac_refresh_changes_nothing_until_both_images_built(tmp_path, case):
    """mac_refresh.sh against stand-in docker and curl. A failed build, a cut stream or
    another refresh's lock leaves the install as it was. The rollback point is only ever
    a build that passed the READY gate (.last-good), taken from the images the containers
    run, with the config and compose files they run with, so a retry after a failed
    refresh keeps the last good one. The config a refresh replaces is kept. It waits for
    :8051 while nothing answers there yet and while the models load. Every failure
    after the swap is reported with the container logs, and a refusal in the server's own
    words, at once: they name the setting to correct. Trees that earlier refreshes left
    go once this one is READY, and only those: by their dated names, the newest
    replaced one kept."""
    script = DEPLOY / "package" / "mac_refresh.sh"
    if not script.is_file():
        pytest.skip("deploy/package is the author's own packaging; not in the public release")
    bin_dir, inst, log = tmp_path / "bin", tmp_path / "inst", tmp_path / "calls.log"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(
        '#!/bin/sh\necho "docker $*" >> "$FAKE_LOG"\ncase "$*" in\n'
        '  build*"$FAKE_BUILD_FAIL"*) [ -z "$FAKE_BUILD_FAIL" ] || exit 1 ;;\n'
        '  "compose up"*) [ -z "$FAKE_UP_FAIL" ] || exit 1 ;;\n'
        '  "compose ps -aq rag") [ -n "$FAKE_NO_CONTAINERS" ] || echo cid-rag ;;\n'
        '  "compose ps -aq embed") [ -n "$FAKE_NO_CONTAINERS" ] || echo cid-embed ;;\n'
        '  "inspect -f {{.Image}} cid-rag") echo sha256:rag-running ;;\n'
        '  "inspect -f {{.Image}} cid-embed") echo sha256:embed-running ;;\n'
        '  inspect*) exit 1 ;;\n'                                                 # no such container
        '  "compose exec"*"curl -f"*) [ -z "$FAKE_QUERY_REFUSED" ] || exit 22 ;;\n'   # -f: an error status, no body
        'esac\ncase "$*" in\n'
        '  "compose exec"*) printf %s "$FAKE_ANSWER"; exit "$FAKE_EXEC_RC" ;;\n'  # the smoke query, inside rag
        'esac\nexit 0\n', encoding="utf-8", newline="\n")
    (bin_dir / "curl").write_text(                       # /health
        '#!/bin/sh\necho "curl $*" >> "$FAKE_LOG"\ncase "$FAKE_HEALTH_REFUSED$1" in 1-f*) exit 22 ;; esac\n'
        'case "$FAKE_SLOW_START$(grep -c "^curl " "$FAKE_LOG")" in\n'
        '  slow1) exit 7 ;;\n'                                                    # nothing answers there yet
        '  slow2) FAKE_HEALTH=\'{"ready":false,"state":"loading","warm_error":null}\' ;;\n'
        'esac\nprintf %s "$FAKE_HEALTH"\n', encoding="utf-8", newline="\n")
    (bin_dir / "timeout").write_text(                    # macOS has none: the script must not need it
        '#!/bin/sh\necho "timeout: not on macOS" >&2\nexit 127\n', encoding="utf-8", newline="\n")
    (bin_dir / "sleep").write_text(                      # no case may wait; a slow start looks again, twice
        '#!/bin/sh\ncase "$FAKE_SLOW_START$(grep -c "^curl " "$FAKE_LOG")" in slow[12]) exit 0 ;; esac\nexit 1\n',
        encoding="utf-8", newline="\n")
    for name in ("docker", "curl", "timeout", "sleep"):
        (bin_dir / name).chmod(0o755)
    (inst / "app").mkdir(parents=True)
    (inst / "app" / "OLD").write_text("old tree", encoding="utf-8")
    (inst / "incoming").mkdir()
    (inst / "incoming" / "config.docker.yaml").write_text("new config", encoding="utf-8")
    running = {"config.docker.yaml": "running config", "docker-compose.yml": "running compose",
               "docker-compose.override.yml": "running override"}
    kept = {f"{name}.prev": text.replace("running", "last good") for name, text in running.items()}
    for name, text in {**running, **kept}.items():
        (inst / name).write_text(text, encoding="utf-8")
    left = ["app.prev-20260101-010101", "app.prev-20260102-010101", "app.new-20260103-010101"]
    not_ours = ["app.prev-keep", "app.prev-20260101", "app.prev-20260101-010101.bak", "app.new-mine", "app.old"]
    for name in left + not_ours:
        (inst / name / "src").mkdir(parents=True)
    trees = lambda names: [n for n in names if (inst / n / "src").is_dir()]   # noqa: E731
    good = inst / ".last-good"                          # the running build passed the gate
    if case != "no_good_record":
        good.write_text("def5678\n", encoding="utf-8")
    if case == "locked":                                # another refresh is running
        (inst / "refresh.lock").mkdir()
    shutil.copy(script, inst / "refresh_app.sh")
    tree = {"VERSION": "9.9.9\n", "deploy/docker/Dockerfile": "", "deploy/docker/docker-compose.yml": "new compose",
            "deploy/package/docker-compose.mac.yml": "new override", "embed-sidecar/Dockerfile.cpu": "",
            "deploy/package/mac_rollback.md": "rollback notes\n", "deploy/package/mac_reranker.sh": "reranker\n",
            "deploy/package/mac_refresh.sh": script.read_text(encoding="utf-8")}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, text in tree.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    ready = '{"ready":true,"state":"ready","warm_error":null}'
    refused = {"health_refused": '{"error":"ValueError: security.serve_only_routes in config.yaml must be a list of '
                                 'strings, got None","guard":"config"}',
               "query_refused": '{"error":"POST /query is refused: security.serve_only_routes in config.yaml does '
                                'not list it","guard":"serve_only"}'}
    env = {**os.environ, "HOME": tmp_path.as_posix(), "FAKE_LOG": log.as_posix(),
           "FAKE_HEALTH": {"not_warm": '{"ready":true,"state":"ready","warm_error":"boom"}',
                           "health_refused": refused["health_refused"]}.get(case, ready),
           "FAKE_HEALTH_REFUSED": "1" if case == "health_refused" else "",
           "FAKE_SLOW_START": "slow" if case == "slow_start" else "",
           "FAKE_QUERY_REFUSED": "1" if case == "query_refused" else "",
           "FAKE_BUILD_FAIL": {"build_fails": "deploy/docker/Dockerfile", "embed_build_fails": "Dockerfile.cpu"}.get(case, ""),
           "FAKE_UP_FAIL": "1" if case == "up_fails" else "",
           "FAKE_NO_CONTAINERS": "1" if case == "no_containers" else "",
           "FAKE_ANSWER": refused["query_refused"] if case == "query_refused" else
                          '{"confidence":"RETRIEVE_ONLY","sources":[%s]}' % ("" if case == "no_sources" else '{"n":1}'),
           "FAKE_EXEC_RC": "28" if case == "query_fails" else "0"}      # 28: curl's time limit
    count = str(len(tree) + (1 if case == "cut_stream" else 0))
    # Seconds normally; the limit only catches a hang (Git Bash forks crawl on a busy PC).
    done = subprocess.run([_bash(), "-c", 'PATH="$PWD/bin:$PATH"; export PATH; exec bash "$0" "$@"',
                           (inst / "refresh_app.sh").as_posix(), "abc1234", count],
                          cwd=tmp_path, input=buf.getvalue(), capture_output=True, timeout=600, env=env)
    out = done.stdout.decode("utf-8", "replace") + done.stderr.decode("utf-8", "replace")
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    tags = [c for c in calls if c.startswith("docker tag ")]
    builds = [i for i, c in enumerate(calls) if c.startswith("docker build ")]
    state = lambda names: {n: (inst / n).read_text(encoding="utf-8") for n in names}   # noqa: E731
    if case == "locked":                                # not its lock to remove; no docker call at all
        assert "another refresh is running" in out and (inst / "refresh.lock").is_dir() and not calls, out
        assert "rmdir" in out and "pgrep" in out, out   # how to tell a stale lock, and clear it
    else:
        assert not (inst / "refresh.lock").exists(), out
    assert trees(not_ours) == not_ours, out
    assert trees(left) == (left if done.returncode else []), out
    if case in ("build_fails", "embed_build_fails", "cut_stream", "locked"):
        assert done.returncode != 0, out
        assert len(builds) == {"build_fails": 1, "embed_build_fails": 2}.get(case, 0), out
        assert (inst / "app" / "OLD").is_file() and not tags, out          # nothing swapped, nothing retagged
        assert state({**running, **kept}) == {**running, **kept}         # config, compose files, rollback point
        assert (inst / "incoming" / "config.docker.yaml").is_file()
        assert not any("compose up" in c for c in calls)
        assert good.read_text(encoding="utf-8") == "def5678\n"          # still the running build's record
        assert not (inst / "ROLLBACK.md").exists() and not list(inst.glob("config.docker.yaml.replaced-*"))
        return
    if case in ("up_fails", "not_warm", "query_fails", "no_sources", *refused):   # reported, with the logs: never silent
        assert done.returncode != 0, out
        why = {"up_fails": "docker compose up exited 1", "not_warm": "the models did not warm",
               "query_fails": "the smoke query got no answer", "no_sources": "the smoke query returned no sources",
               "health_refused": ":8051 is not ready after", "query_refused": "the smoke query returned no sources"}
        report = (inst / "refresh.log").read_text(encoding="utf-8")
        assert f"FAILED: {why[case]}" in report and refused.get(case, "") in report, out
        assert any(c.startswith("docker compose logs") for c in calls), out
        assert not good.exists(), out               # a retry must not make this build the rollback point
        return
    assert done.returncode == 0, out
    assert (inst / "app" / "VERSION").is_file() and not (inst / "app" / "OLD").exists()
    assert [p.name for p in inst.glob("app.prev-*/OLD")] == ["OLD"]
    assert state(running) == {"config.docker.yaml": "new config", "docker-compose.yml": "new compose",
                              "docker-compose.override.yml": "new override"}
    assert [p.read_text(encoding="utf-8") for p in inst.glob("config.docker.yaml.replaced-*")] == ["running config"]
    up = next(i for i, c in enumerate(calls) if "compose up -d --force-recreate" in c)
    assert len(builds) == 2 and max(builds) < calls.index(tags[0]) and up > calls.index(tags[-1])
    assert sum(c.startswith("curl ") for c in calls) == (3 if case == "slow_start" else 1), calls
    if case in ("ok", "slow_start"):              # what the containers ran, with the files they ran it with
        assert state(kept) == {f"{name}.prev": text for name, text in running.items()}
        assert tags[:2] == ["docker tag sha256:rag-running noetrix-rag:prev",
                            "docker tag sha256:embed-running noetrix-embed:prev"]
    else:                                         # no record it passed, or nothing running: keep the rollback point
        assert state(kept) == kept and not any(t.endswith(":prev") for t in tags)
    assert tags[-2:] == ["docker tag noetrix-rag:next noetrix-rag:0.34", "docker tag noetrix-embed:next noetrix-embed:cpu"]
    assert "READY" in (inst / "refresh.log").read_text(encoding="utf-8")
    assert good.read_text(encoding="utf-8").strip() == "abc1234"         # this build passed the gate
    assert state(["ROLLBACK.md", "start_reranker.sh"]) == {            # they ship with their tree
        "ROLLBACK.md": "rollback notes\n", "start_reranker.sh": "reranker\n"}


@pytest.mark.skipif(_bash() is None, reason="no bash")
@pytest.mark.parametrize("case", ["two_at_once", "build_fails"])
def test_a_push_to_the_mac_shares_no_file_with_another(tmp_path, case):
    """mac_push.sh against a stand-in ssh that runs the Mac's commands here, with the real
    refresh script and a stand-in docker. A push looks for the lock once, before it uploads,
    and only its refresh takes it, so a second push can upload in between, here one of an
    older commit. The first must still run its own commit's refresh script, install its own
    config, and leave alone what the second one uploaded. A push takes its uploads away
    again, also when its refresh fails, and then it fails too."""
    push = DEPLOY / "package" / "mac_push.sh"
    if not push.is_file():
        pytest.skip("deploy/package is the author's own packaging; not in the public release")
    repo, inst = tmp_path / "repo", tmp_path / "mac" / "RAG" / "noetrix"

    def write(root, files):
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8", newline="\n")

    write(tmp_path / "bin", {
        "ssh": '#!/bin/sh\nfor cmd; do :; done\n'               # its last argument: the Mac's command line
               'case $cmd in "bash "*)\n'                       # the uploads are done, the refresh starts
               '  [ -z "$FAKE_UPLOAD_ONLY" ] || exec cat >/dev/null\n'
               '  [ -z "$FAKE_SECOND" ] || FAKE_UPLOAD_ONLY=1 bash "$FAKE_PUSH" "$FAKE_SECOND" live.yaml </dev/null ;;\n'
               'esac\nHOME=$FAKE_MAC\nexec sh -c "$cmd"\n',
        "docker": '#!/bin/sh\ncase "$*" in\n  build*) exit "$FAKE_BUILD_RC" ;;\n'
                  '  "compose exec"*) echo \'{"confidence":"RETRIEVE_ONLY","sources":[{"n":1}]}\' ;;\nesac\n',
        "curl": '#!/bin/sh\necho \'{"ready":true,"state":"ready","warm_error":null}\'\n',
        "sleep": "#!/bin/sh\nexit 1\n"})
    for stand_in in (tmp_path / "bin").iterdir():
        stand_in.chmod(0o755)
    write(inst, {"config.docker.yaml": "running config"})
    refresh = (DEPLOY / "package" / "mac_refresh.sh").read_text(encoding="utf-8")
    for commit in ("older", "newer"):
        write(repo, {"VERSION": "9.9.9\n", "deploy/docker/Dockerfile": "", "deploy/docker/docker-compose.yml": "",
                     "deploy/docker/make_docker_config.py": "", "deploy/package/docker-compose.mac.yml": "",
                     "embed-sidecar/Dockerfile.cpu": "",
                     "deploy/package/mac_refresh.sh": f"{refresh}echo 'the {commit} refresh script ran'\n",
                     "deploy/package/make_personal_config.py":
                         f"import sys  # --running\nopen(sys.argv[-1], 'w').write('{commit} config')\n"})
        for args in (["init", "-q"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", commit]):
            subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, timeout=60)
    env = {**os.environ, "TMPDIR": tmp_path.as_posix(), "NOETRIX_PYTHON": Path(sys.executable).as_posix(),
           "NOETRIX_MAC": "nobody@mac.invalid",         # nowhere, should the stand-in ever be missed
           "FAKE_MAC": (tmp_path / "mac").as_posix(), "FAKE_PUSH": push.as_posix(),
           "FAKE_SECOND": "HEAD~1" if case == "two_at_once" else "", "FAKE_BUILD_RC": "1" if case == "build_fails" else "0"}
    done = subprocess.run([_bash(), "-c", 'PATH="$PWD/bin:$PATH"; export PATH; cd repo; exec bash "$0" HEAD live.yaml',
                           push.as_posix()], cwd=tmp_path, capture_output=True, timeout=600, env=env)
    out = done.stdout.decode("utf-8", "replace") + done.stderr.decode("utf-8", "replace")
    config = (inst / "config.docker.yaml").read_text(encoding="utf-8")
    uploads = [p.read_text(encoding="utf-8") for p in (inst / "incoming").iterdir()]
    scripts = [p.name for p in inst.glob("*refresh_app*") if p.name != "refresh_app.sh"]
    if case == "build_fails":
        assert done.returncode != 0 and "the rag image did not build" in out, out
        assert (config, uploads, scripts) == ("running config", [], []), out
        return
    assert "the newer refresh script ran" in out and config == "newer config", out
    assert done.returncode == 0, out
    assert uploads == ["older config"] and len(scripts) == 1, scripts          # for the second push's own refresh


def test_the_mac_rollback_notes_move_the_tags_the_refresh_runs():
    """ROLLBACK.md's two ways back first check that every file and image they need is
    there (a half-done rollback left the new images under the old config), keep the
    config they replace, restore a config with its compose files, retag exactly the images
    the refresh (and the compose override) run, never rebuild the current tree, and only
    once that is up record the build they brought back as the last good one (so the next
    refresh keeps it as the rollback point). Both say they activate the main vault."""
    doc, script = DEPLOY / "package" / "mac_rollback.md", DEPLOY / "package" / "mac_refresh.sh"
    if not doc.is_file():
        pytest.skip("deploy/package is the author's own packaging; not in the public release")
    text = doc.read_text(encoding="utf-8")
    tags = dict(re.findall(r"(?m)^(rag_img|embed_img)=(\S+)$", script.read_text(encoding="utf-8")))
    cmds = [ln.strip() for ln in text.splitlines() if ln.startswith("    cd ~/RAG/noetrix && ")]
    assert len(cmds) == 2
    files = ("config.docker.yaml", "docker-compose.yml", "docker-compose.override.yml")
    for cmd, src in zip(cmds, ("prev", "0.33-baseline")):
        assert cmd.split(" && ") == [
            "cd ~/RAG/noetrix", *(f"test -f {name}.{src}" for name in files),
            f"docker image inspect noetrix-rag:{src} noetrix-embed:{src} >/dev/null",
            "cp config.docker.yaml config.docker.yaml.replaced-$(date +%Y%m%d-%H%M%S)",
            *(f"cp {name}.{src} {name}" for name in files),
            f"docker tag noetrix-rag:{src} {tags['rag_img']}", f"docker tag noetrix-embed:{src} {tags['embed_img']}",
            "docker compose up -d --force-recreate --no-build", f"echo {src} > .last-good"]
    sections = re.split(r"(?m)^## ", text)
    for title in ("Undo the last refresh", "Back to the 0.33 baseline"):
        assert "activates the main vault" in next(s for s in sections if s.startswith(title)), title


@pytest.mark.parametrize("path", DOCKERFILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_dockerfiles_pin_their_base_and_drop_root(path):
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    froms = [ln for ln in lines if ln.upper().startswith("FROM ")]
    assert froms and all("@sha256:" in ln for ln in froms), f"{path.name}: base image not pinned by digest"
    users = [ln.split(None, 1)[1] for ln in lines if ln.upper().startswith("USER ")]
    assert users, f"{path.name}: no USER, so the container runs as root"
    # Numeric (or an ARG that is): Kubernetes' runAsNonRoot cannot verify a name.
    assert not re.match(r"^[A-Za-z_][\w-]*$", users[-1]), f"{path.name}: USER {users[-1]!r} is a name, not a uid"


def test_the_app_image_installs_python_packages_with_a_pinned_uv():
    """uv, not pip, installs the app image's packages, and uv itself is pinned so a
    rebuild cannot pick up a different resolver."""
    text = (DOCKER / "Dockerfile").read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines()]
    runs = " ".join(ln for ln in lines if ln and not ln.startswith("#")).replace("\\ ", "")
    runs = [r.strip() for r in re.split(r"\b(?=RUN |COPY |ENV |ARG |FROM |USER |WORKDIR )", runs)]
    assert not [ln for ln in runs if re.search(r"(^|\s)pip install\b", ln)
                and "uv pip install" not in ln and not re.search(r'"?uv==', ln)], \
        "a plain pip install is left in the app Dockerfile"
    assert any(re.search(r'pip install --no-cache-dir "?uv==\d+\.\d+\.\d+"?', ln) for ln in runs)
    installs = [ln for ln in runs if "uv pip install" in ln]
    assert len(installs) == 2 and all("--system" in ln for ln in installs)
    assert any("torch==" in ln for ln in installs) and any("requirements.txt" in ln for ln in installs)


def test_the_app_image_copies_a_list_not_the_whole_context():
    lines = (DOCKER / "Dockerfile").read_text(encoding="utf-8").splitlines()
    copies = [ln for ln in lines if ln.strip().upper().startswith("COPY ")]
    assert copies
    for ln in copies:
        assert not re.search(r"\bCOPY\b(\s+--\S+)*\s+\.\s", ln), f"whole-context COPY: {ln.strip()}"


def test_the_build_context_rules_keep_the_corpus_and_secrets_out():
    rules = {ln.strip() for ln in (DOCKER / "Dockerfile.dockerignore").read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")}
    for must in ("**/.env", "**/data", "**/rag_data", "**/*.jsonl", "**/*.pkl", "**/config.yaml",
                 "eval/sets", "eval/graph_sets", "eval/route_sets", "eval/smoke", "eval/runs", "eval/seeds"):
        assert must in rules, f"Dockerfile.dockerignore does not exclude {must}"
    assert "!**/.env.example" in rules
    for sidecar in ("ocr-sidecar", "embed-sidecar"):
        allow = [ln.strip() for ln in (ROOT / sidecar / ".dockerignore").read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.lstrip().startswith("#")]
        assert allow[0] == "*", f"{sidecar}/.dockerignore is not an allowlist"


def _workflow(name: str) -> tuple[dict, dict]:
    """A GitHub workflow and what starts it."""
    path = ROOT / ".github" / "workflows" / name
    if not path.is_file():
        pytest.skip("the workflow is not part of this checkout")
    wf = yaml.safe_load(path.read_text(encoding="utf-8"))
    return wf, wf.get("on") or wf.get(True)         # YAML 1.1 reads a bare `on` as True


def test_ci_runs_the_suite_for_every_pull_request_and_a_push_only_on_the_public_repository():
    """Actions minutes are free on the public repository only. Every other copy runs the suite for a pull request, or
    when someone starts it by hand, and does not pay for it again when that work is pushed on."""
    wf, triggers = _workflow("tests.yml")
    assert set(triggers) == {"push", "pull_request", "workflow_dispatch"}
    assert triggers["pull_request"] is None         # no filter: a change to the docs can break a test too
    rule = wf["jobs"]["pytest"]["if"].replace("||", "or").replace("&&", "and")

    def runs(event: str, repository: str) -> bool:
        return eval(rule, {"github": SimpleNamespace(event_name=event, repository=repository)})

    for event in triggers:
        assert runs(event, "AlbertHakobyan070/Advanced-Obsidian-RAG")
        assert runs(event, "someone/another-copy") is (event != "push")
    # A newer push to a pull request replaces the run that is still going.
    assert wf["concurrency"]["cancel-in-progress"] is True and "pull_request.number" in wf["concurrency"]["group"]


def test_ci_builds_images_only_when_started_by_hand_and_pushes_them_only_when_asked():
    """Started by pull requests, the builds used up a month's Actions minutes, and no other job could run."""
    wf, triggers = _workflow("docker-build.yml")
    assert set(triggers) == {"workflow_dispatch"}
    for job in ("manifests", "images"):
        text = yaml.safe_dump(wf["jobs"][job])
        assert "login-action" not in text and "packages" not in text, f"{job} can reach a registry"
        for step in wf["jobs"][job]["steps"]:
            if "build-push-action" in step.get("uses", ""):
                assert step["with"]["push"] is False
    publish = wf["jobs"]["publish"]
    assert "workflow_dispatch" in publish["if"] and "inputs.publish" in publish["if"]
    assert triggers["workflow_dispatch"]["inputs"]["publish"]["default"] is False


def test_ci_builds_every_image():
    """The CPU embedding image was once missing from the list, and nothing said so."""
    wf, _ = _workflow("docker-build.yml")
    built = {b["file"]: b for b in wf["jobs"]["images"]["strategy"]["matrix"]["include"]}
    assert set(built) == {p.relative_to(ROOT).as_posix() for p in DOCKERFILES}
    assert built["embed-sidecar/Dockerfile.cpu"]["platforms"] == "linux/amd64,linux/arm64"


def _ignore_rules(path: Path) -> list[tuple[bool, re.Pattern]]:
    """A .dockerignore as (is_exception, regex), compiled the way moby's
    patternmatcher does: `**` spans directories, `*` and `?` stop at `/`."""
    rules = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pattern = line.lstrip("!").strip("/")
        out, i = "^", 0
        while i < len(pattern):
            if pattern[i:i + 2] == "**":
                i += 2
                if pattern[i:i + 1] == "/":
                    i += 1
                    out += "(?:.*/)?"
                else:
                    out += ".*"
                continue
            out += "[^/]*" if pattern[i] == "*" else "[^/]" if pattern[i] == "?" else re.escape(pattern[i])
            i += 1
        rules.append((negated, re.compile(out + "$")))
    return rules


def _ignored(rel: str, rules) -> bool:
    """moby's MatchesOrParentMatches: the last matching rule wins, and a rule that
    matches a parent directory excludes everything beneath it."""
    parts = rel.split("/")
    matched = False
    for negated, rx in rules:
        if negated != matched:
            continue
        if rx.match(rel) or any(rx.match("/".join(parts[:n])) for n in range(1, len(parts))):
            matched = not negated
    return matched


RULES = DOCKER / "Dockerfile.dockerignore"


def test_every_file_the_app_dockerfile_copies_is_in_the_build_context():
    """A COPY source that Dockerfile.dockerignore excludes is not in the context, and
    the build fails. This bit once: `deploy` was excluded as a folder while the
    Dockerfile copies three files out of deploy/docker -- invisible in the flat
    release-archive layout, fatal in a checkout (and in CI)."""
    rules = _ignore_rules(RULES)
    args = {"APP_DIR": ".", "DEPLOY_DIR": "deploy/docker"}      # the checkout layout's defaults
    checked = 0
    for ln in (DOCKER / "Dockerfile").read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln.upper().startswith("COPY ") or "--from" in ln:
            continue
        tokens = [t for t in ln.split()[1:] if not t.startswith("--")]
        for src in tokens[:-1]:                                   # the last token is the destination
            src = re.sub(r"\$\{(\w+)\}", lambda m: args[m.group(1)], src)
            src = re.sub(r"^\./", "", src)
            found = sorted(ROOT.glob(src))
            assert found, f"COPY source {src!r} matches nothing in the repo"
            for hit in found:
                files = [p for p in hit.rglob("*") if p.is_file() and "__pycache__" not in p.parts] \
                    if hit.is_dir() else [hit]
                kept = [p for p in files if not _ignored(p.relative_to(ROOT).as_posix(), rules)]
                assert kept, f"COPY {src!r}: every file under {hit.relative_to(ROOT)} is excluded by Dockerfile.dockerignore"
                checked += 1
    assert checked >= 6


def test_the_ignore_rules_behave_as_documented_in_both_layouts():
    rules = _ignore_rules(RULES)
    kept_in_checkout = ["main.py", "src/utils/config_loader.py", "webui/index.html", "eval/bench/cli.py",
                        "eval/configs.yaml", "requirements.txt", ".env.example",
                        "deploy/docker/constraints.txt", "deploy/docker/docker-entrypoint.sh",
                        "deploy/docker/healthcheck.sh"]
    sent_never = ["data/chunks.jsonl", "data/vaults/x/chroma_db/chroma.sqlite3", "rag_data/bm25_index.pkl",
                  ".env", "deploy/docker/.env", "config.yaml", "deploy/docker/config.docker.yaml",
                  "eval/sets/books.yaml", "eval/graph_sets/pilot-multihop.yaml",
                  "eval/route_sets/route-covered.yaml", "eval/smoke/smoke.yaml", "eval/runs/r1/run.json",
                  "eval/seeds/s.jsonl", ".git/config",
                  "logs/jobs/j1.log", "src/ingestion/__pycache__/x.pyc"]
    assert not [p for p in kept_in_checkout if _ignored(p, rules)]
    assert [p for p in sent_never if not _ignored(p, rules)] == []
    # The release-archive layout: code under app/, the CORPUS at the root.
    kept_in_archive = ["app/main.py", "app/src/utils/config_loader.py", "app/webui/index.html",
                       "app/eval/sets/books.yaml",              # the author's own sets ship on purpose
                       "constraints.txt", "docker-entrypoint.sh", "healthcheck.sh", "Dockerfile"]
    never_in_archive = ["data/chunks.jsonl", "rag_data/chroma_db/chroma.sqlite3", "rag_data/bm25_index.pkl",
                        ".env", "config.docker.yaml", "app/data/x.jsonl", "app/logs/j.log"]
    assert not [p for p in kept_in_archive if _ignored(p, rules)]
    assert [p for p in never_in_archive if not _ignored(p, rules)] == []


def test_the_smoke_questions_stay_out_of_the_image():
    """The smoke set quotes the vault like the other question sets, and the Dockerfile
    copies all of eval/. The archive keeps the sets it carries, under app/eval/."""
    rules = _ignore_rules(RULES)
    assert _ignored("eval/sets/books.yaml", rules)
    assert _ignored("eval/smoke/smoke.yaml", rules)
    assert not _ignored("app/eval/smoke/smoke.yaml", rules)


def test_shell_scripts_have_unix_line_endings():
    for sh in DOCKER.glob("*.sh"):
        assert b"\r" not in sh.read_bytes(), f"{sh.name} has CRLF; the container cannot run it"


def test_the_mcp_server_starts_in_the_background_and_is_published_only_on_loopback():
    entry = (DOCKER / "docker-entrypoint.sh").read_text(encoding="utf-8")
    launch = "python mcp_server.py --http --host 0.0.0.0 &"
    assert launch in entry.splitlines()
    assert entry.index(launch) < entry.index("python -m uvicorn manage_api:app")   # before the console starts
    rag = yaml.safe_load((DOCKER / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["rag"]
    assert "127.0.0.1:${NOETRIX_MCP_PORT:-8053}:8053" in rag["ports"]
    # MCP is optional: a down MCP server must never mark the RAG unhealthy.
    assert "mcp" not in (DOCKER / "healthcheck.sh").read_text(encoding="utf-8").lower()
    deployment = next(d for d in yaml.safe_load_all((K8S / "base" / "rag.yaml").read_text(encoding="utf-8"))
                      if d and d["kind"] == "Deployment")
    assert {"name": "mcp", "containerPort": 8053} in deployment["spec"]["template"]["spec"]["containers"][0]["ports"]


# ---------------------------------------------------------------------------
# Kubernetes
# ---------------------------------------------------------------------------

KUBECTL = shutil.which("kubectl")
needs_kubectl = pytest.mark.skipif(KUBECTL is None, reason="kubectl (which embeds kustomize) is not installed")


@pytest.fixture(scope="module")
def k8s_tree(tmp_path_factory):
    """A scratch copy of deploy/k8s with the generated config in place, so the repo
    tree is never written to and the test does not depend on a leftover file."""
    gen = _load(DOCKER / "make_docker_config.py", "make_docker_config_k8s")
    root = tmp_path_factory.mktemp("k8s") / "k8s"
    shutil.copytree(K8S, root, ignore=shutil.ignore_patterns("config.docker.yaml"))
    assert gen.main(["x", str(ROOT / "config.example.yaml"), str(root / "base" / "config.docker.yaml")]) == 0
    # An overlay that turns on every component, to prove they all render together.
    sink = root / "overlays" / "everything"
    sink.mkdir()
    sink.joinpath("kustomization.yaml").write_text(
        "apiVersion: kustomize.config.k8s.io/v1beta1\nkind: Kustomization\n"
        "resources: [../../base]\n"
        "components: [../../components/paddleocr, ../../components/rerank, ../../components/embed-gpu]\n"
        "images:\n  - {name: noetrix-rag, newTag: t}\n  - {name: noetrix-paddleocr, newTag: t}\n"
        "  - {name: noetrix-embed, newTag: t}\n", encoding="utf-8")
    gpu = root / "overlays" / "gpu-ocr"
    gpu.mkdir()
    gpu.joinpath("kustomization.yaml").write_text(
        "apiVersion: kustomize.config.k8s.io/v1beta1\nkind: Kustomization\n"
        "resources: [../../base]\ncomponents: [../../components/paddleocr-gpu]\n"
        "images:\n  - {name: noetrix-rag, newTag: t}\n  - {name: noetrix-paddleocr-gpu, newTag: t}\n", encoding="utf-8")
    return root


def _render(root: Path, overlay: str) -> list[dict]:
    done = subprocess.run([KUBECTL, "kustomize", str(root / "overlays" / overlay)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return [d for d in yaml.safe_load_all(done.stdout) if d]


OVERLAYS = ["local", "cloud", "everything", "gpu-ocr"]


def _unknown_fields(value, model, path="") -> list[str]:
    """Field names the API would reject, found by walking a manifest against the
    typed models in the `kubernetes` client (generated from the OpenAPI spec)."""
    from kubernetes import client
    problems: list[str] = []
    if isinstance(model, str):
        m = re.match(r"list\[(.+)\]", model)
        if m:
            for i, item in enumerate(value or []):
                problems += _unknown_fields(item, m.group(1), f"{path}[{i}]")
            return problems
        m = re.match(r"dict\(str, (.+)\)", model)
        if m:
            for k, item in (value or {}).items():
                problems += _unknown_fields(item, m.group(1), f"{path}.{k}")
            return problems
        cls = getattr(client, model, None)
        if cls is None or not hasattr(cls, "openapi_types"):
            return problems              # a scalar or an opaque type
        model = cls
    if not isinstance(value, dict):
        return problems
    by_json = {json_name: attr for attr, json_name in model.attribute_map.items()}
    for key, sub in value.items():
        if key not in by_json:
            problems.append(f"{path}.{key} is not a field of {model.__name__}")
            continue
        problems += _unknown_fields(sub, model.openapi_types[by_json[key]], f"{path}.{key}")
    return problems


KINDS = {"Deployment": "V1Deployment", "Service": "V1Service", "PersistentVolumeClaim": "V1PersistentVolumeClaim",
         "ConfigMap": "V1ConfigMap", "Namespace": "V1Namespace", "Secret": "V1Secret"}


@needs_kubectl
@pytest.mark.parametrize("overlay", OVERLAYS)
def test_every_overlay_renders_with_only_fields_the_api_accepts(k8s_tree, overlay):
    pytest.importorskip("kubernetes")
    docs = _render(k8s_tree, overlay)
    assert docs
    for doc in docs:
        assert doc["kind"] in KINDS, f"unexpected kind {doc['kind']}"
        bad = _unknown_fields(doc, KINDS[doc["kind"]], doc["kind"] + "/" + doc["metadata"]["name"])
        assert not bad, "\n".join(bad)


@needs_kubectl
@pytest.mark.parametrize("overlay", OVERLAYS)
def test_workloads_have_probes_limits_pinned_images_and_no_added_privilege(k8s_tree, overlay):
    for doc in _render(k8s_tree, overlay):
        if doc["kind"] != "Deployment":
            continue
        name = doc["metadata"]["name"]
        pod = doc["spec"]["template"]["spec"]
        assert doc["spec"]["replicas"] == 1 and doc["spec"]["strategy"]["type"] == "Recreate", \
            f"{name}: single writer on a ReadWriteOnce volume"
        # Kubernetes injects RAG_PORT=tcp://ip:8051 for a Service named `rag` -- the
        # variable the entrypoint reads as a port NUMBER -- unless service links are off.
        assert pod.get("enableServiceLinks") is False, f"{name}: service-link variables can shadow its settings"
        assert pod.get("automountServiceAccountToken") is False, \
            f"{name}: no container calls the Kubernetes API, so none carries its token"
        for c in pod["containers"]:
            where = f"{name}/{c['name']}"
            assert c["resources"]["requests"]["memory"] and c["resources"]["limits"]["memory"], where
            assert {"startupProbe", "readinessProbe", "livenessProbe"} <= set(c), f"{where}: missing a probe"
            assert not c.get("securityContext", {}).get("privileged"), where
            assert ":latest" not in c["image"], f"{where}: {c['image']}"
            # Our own images are overlay-named (no tag or digest in the base); a
            # full reference must be pinned.
            if "/" in c["image"] or "@" in c["image"]:
                assert "@sha256:" in c["image"] or not c["image"].endswith(":latest"), where
        if name != "freellmapi" and name != "rerank":     # the upstream images that declare root
            sc = pod["securityContext"]
            assert sc["runAsNonRoot"] is True and sc["runAsUser"] == 10001 and sc["fsGroup"] == 10001, name


@needs_kubectl
def test_the_rag_pod_is_ready_only_when_the_index_is_and_the_console_stays_reachable(k8s_tree):
    docs = _render(k8s_tree, "local")
    rag = next(d for d in docs if d["kind"] == "Deployment" and d["metadata"]["name"] == "rag")
    c = rag["spec"]["template"]["spec"]["containers"][0]
    assert c["readinessProbe"]["exec"]["command"] == ["healthcheck.sh"]            # "ready":true
    assert c["livenessProbe"]["exec"]["command"] == ["healthcheck.sh", "live"]     # not the index
    assert c["startupProbe"]["exec"]["command"] == ["healthcheck.sh", "live"]
    console = next(d for d in docs if d["kind"] == "Service" and d["metadata"]["name"] == "rag-console")
    assert console["spec"]["publishNotReadyAddresses"] is True
    cm = [d for d in docs if d["kind"] == "ConfigMap"]
    assert len(cm) == 1 and "config.yaml" in cm[0]["data"]
    assert re.fullmatch(r"noetrix-config-[a-z0-9]+", cm[0]["metadata"]["name"])    # hashed: a config change rolls the pod


@needs_kubectl
def test_the_proxy_is_probed_on_the_endpoint_that_needs_no_key(k8s_tree):
    """The pinned FreeLLMAPI answers /v1/models with 401 without a key (found by running
    it), so a probe there would never go ready. /api/ping is what the image's own
    HEALTHCHECK uses."""
    proxy = next(d for d in _render(k8s_tree, "local")
                 if d["kind"] == "Deployment" and d["metadata"]["name"] == "freellmapi")
    c = proxy["spec"]["template"]["spec"]["containers"][0]
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert c[probe]["httpGet"]["path"] == "/api/ping", probe


@needs_kubectl
def test_no_overlay_renders_a_secret(k8s_tree):
    """Secrets are created out of band; a rendered Secret would mean a value, or an
    empty one that overwrites the real thing on every apply."""
    for overlay in OVERLAYS:
        assert all(d["kind"] != "Secret" for d in _render(k8s_tree, overlay)), overlay


def test_the_secret_template_has_keys_but_no_values():
    docs = [d for d in yaml.safe_load_all((K8S / "base" / "secret.template.yaml").read_text(encoding="utf-8")) if d]
    assert {d["metadata"]["name"] for d in docs} == {"noetrix-proxy", "noetrix-provider-keys"}
    for d in docs:
        assert d["kind"] == "Secret"
        assert not any(d.get("stringData", {}).values()), f"{d['metadata']['name']} carries a value"
        assert "data" not in d
    base = yaml.safe_load((K8S / "base" / "kustomization.yaml").read_text(encoding="utf-8"))
    assert "secret.template.yaml" not in base["resources"]
