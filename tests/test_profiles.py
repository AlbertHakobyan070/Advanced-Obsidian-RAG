"""Execution profiles (0.33 T7): a named bundle of request fields, chosen per call with
`profile` on /search, /query, a /compare branch, /answer and /evidence_pack, and with
`main.py query --profile`. Per call: an explicit request field > profile > preset > the
configured defaults. A profile is resolved at the request edge, so the pipeline never
sees one.

Fully offline: warm-pipeline stand-ins (one test runs a real RAGPipeline over empty
stand-in parts), and the real lifespan over a stand-in pipeline build; no model, index
or backend. The MCP check runs over tests/test_mcp_bridge.py's `live` fixture, imported
with the `apps` and `services` fixtures it requests; that file's private helpers are
copied, not imported.
"""
import re
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anyio
import pytest
import yaml
from fastapi import HTTPException
from mcp import Client

import serve_api as S
from src.pipeline import RAGPipeline
from src.profiles import DEFAULT_PROFILES, PROFILE_KEYS, fill, load_profiles
from src.retrieval.relevance_gate import GATE_SCORERS
from src.retrieval.reranker import RERANK_MODES
from src.retrieval.retriever import LANES, RetrievedDoc
from src.utils.config_loader import Config
from test_mcp_bridge import apps, live, services  # noqa: F401  (fixtures; live requests the other two)

ROOT = Path(__file__).resolve().parents[1]
HELP = ("Named execution profile from GET /schema `profiles` (fast | balanced | strict as shipped). "
        "Fields you set yourself win.")
GUIDANCE = ("profile picks the depth: fast (no reranker; file discovery and exact lookups), balanced, "
            "strict (full pool, full citation audit).")
# What /search, /evidence_pack and a /compare branch take of fast: all of it but audit_mode.
FAST_RETRIEVAL = {k: v for k, v in DEFAULT_PROFILES["fast"].items() if k != "audit_mode"}
DOCS = [RetrievedDoc(id="a", text="Alpha is the first letter.", metadata={"filename": "a.md"})]
LLM = SimpleNamespace(provider="openai", model="fake", backend="fake")


class _Recorder:
    """A generator stand-in that records the keywords each call got."""
    llm = LLM

    def __init__(self):
        self.kwargs = []

    def generate(self, q, docs, **kw):
        self.kwargs.append(kw)
        return SimpleNamespace(text="ok", confidence="HIGH", citations=[], sources=docs, usage=None,
                               verification=None, audit=None, timings={})


def _install(monkeypatch, generator=None) -> list[dict]:
    """A warm-pipeline stand-in serving every endpoint from DOCS, with the profiles the
    lifespan loads from a config that has no `profiles` key (the shipped ones). Returns
    the keywords of every search, /evidence_pack's graph_search included."""
    seen = []

    def search(q, **kw):
        seen.append(kw)
        return DOCS, {"rerank_mode": "lexical"}

    def graph_search(q, graph=None, **kw):
        seen.append(kw)
        return [], {"graph": {"provenance": [], "added_ids": [], "paths": [], "stats": None}}
    rows = {"ids": ["a"], "documents": [DOCS[0].text], "metadatas": [DOCS[0].metadata]}
    monkeypatch.setattr(S, "_HISTORY", deque(maxlen=50))
    monkeypatch.setitem(S._STATE, "cfg", Config({}, ROOT))
    monkeypatch.setitem(S._STATE, "profiles", load_profiles(Config({}, ROOT)))
    monkeypatch.setitem(S._STATE, "rag", SimpleNamespace(
        search=search, graph_search=graph_search, generator=generator or _Recorder(), presets={},
        retriever=SimpleNamespace(_get_collection=lambda: SimpleNamespace(get=lambda **kw: rows)),
        generated_mode="drop", provenance_map={}))
    return seen


def _boot(monkeypatch, cfg_data) -> tuple[dict, dict | None]:
    """:8051's real lifespan over a config holding `cfg_data`: GET /health's report and the
    profiles it loaded. The pipeline build is a stand-in, reached only when the profiles pass."""
    monkeypatch.setattr(S, "load_config", lambda *a, **k: Config(cfg_data, ROOT))
    monkeypatch.setattr(S, "RAGPipeline", SimpleNamespace(from_config=lambda cfg: SimpleNamespace()))

    async def go():
        async with S.lifespan(S.app):
            return S.health(), S._STATE.get("profiles")
    return anyio.run(go)


def _tools(server) -> dict:
    """tools/list over an in-process client (tests/test_mcp_bridge.py's _list)."""
    async def go():
        async with Client(server) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    return anyio.run(go)


# ---- the config block and its loader ----

@pytest.mark.parametrize("name", ["config.example.yaml", "config.yaml"])
def test_shipped_profiles_load_from_each_config_present(name):
    if not (ROOT / name).is_file():
        pytest.skip(f"no {name} in this checkout")
    # Parsed directly: load_config would also load .env and configure the taxonomy.
    cfg = Config(yaml.safe_load((ROOT / name).read_text(encoding="utf-8-sig")), ROOT)
    assert cfg.get("profiles") == DEFAULT_PROFILES       # written out, not the fallback
    profiles = load_profiles(cfg)
    assert list(profiles) == ["fast", "balanced", "strict"]
    assert profiles == DEFAULT_PROFILES
    assert S.checked_profiles(cfg) == DEFAULT_PROFILES  # and they pass the boot check


def test_config_without_a_profiles_key_gets_the_defaults(monkeypatch):
    """An install whose config predates 0.33, and every public install built from its own
    config.yaml, must accept the `profile: "fast"` the skills teach."""
    profiles = load_profiles(Config({"retrieval": {}}, ROOT))
    assert profiles == DEFAULT_PROFILES
    profiles["fast"]["rerank"] = "lexical"               # fresh dicts: the defaults stay as shipped
    assert DEFAULT_PROFILES["fast"]["rerank"] == "none"
    health, loaded = _boot(monkeypatch, {})              # and the API comes up with them
    assert (health["ready"], health["state"]) == (True, "ready")
    assert loaded == DEFAULT_PROFILES


def test_an_empty_profiles_block_means_none():
    assert load_profiles(Config({"profiles": {}}, ROOT)) == {}
    # A bare `profiles:` is YAML null: neither none nor the defaults, but an error with the fix.
    with pytest.raises(ValueError, match=r"^profiles must be a mapping .*profiles: \{\} for none"):
        load_profiles(Config(yaml.safe_load("profiles:\n"), ROOT))


def test_unknown_profile_key_raises():
    """A profile takes request fields only: preset (the question's shape) stays per call,
    and a config spelling such as rerank_mode is not a request name."""
    for key in ("preset", "rerank_mode"):
        with pytest.raises(ValueError, match=rf"^profiles\.fast\.{key}: not a field a profile can set"):
            load_profiles(Config({"profiles": {"fast": {"rerank": "none", key: "x"}}}, ROOT))


def test_a_profile_name_must_be_usable_as_a_branch_id():
    """GET /compare/options turns a name into the branch id profile_<name>, which POST /compare
    must accept: a string of 1-56 of A-Z a-z 0-9 _ . -. YAML reads a bare 1 or on as a number
    or a boolean, so those are refused with the fix too."""
    for key, shown in (("1", "1"), ("on", "True"), ("'my profile'", "my profile"), ("x" * 57, "x" * 57)):
        with pytest.raises(ValueError, match=rf"^profiles\.{re.escape(shown)}: .*quote it, or rename it$"):
            load_profiles(Config(yaml.safe_load(f"profiles:\n  {key}: {{hyde: false}}\n"), ROOT))
    longest = "a.B-c_9" + "x" * 49                        # 56 characters, every allowed kind
    assert list(load_profiles(Config({"profiles": {longest: {}}}, ROOT))) == [longest]
    S.CompareBranchIn(id=f"profile_{longest}")            # its branch id still posts


def test_profile_with_hyde_on_fails_the_build(monkeypatch):
    """HyDE ships off and only a call turns it on (tests/test_hyde_off_and_legacy_eval_gone.py):
    a profile may turn it off, never on, and the API then comes up failed, naming it."""
    with pytest.raises(ValueError, match=r"^profiles\.deep\.hyde is True: a profile cannot turn HyDE on"):
        load_profiles(Config({"profiles": {"deep": {"hyde": True}}}, ROOT))
    health, _ = _boot(monkeypatch, {"profiles": {"deep": {"rerank_pool": 0, "hyde": True}}})
    assert (health["ready"], health["state"]) == (False, "failed")
    assert health["error"].startswith("ValueError: profiles.deep.hyde is True")
    assert load_profiles(Config({"profiles": {"lean": {"hyde": False}}}, ROOT)) == {"lean": {"hyde": False}}


def test_a_bad_value_raises_naming_profile_and_key(monkeypatch):
    """Each bundle is checked against QueryIn at startup: model_copy does not re-validate,
    so a bad value would otherwise reach the pipeline on the first call naming it."""
    health, _ = _boot(monkeypatch, {"profiles": {"strict": {"rerank_pool": -1, "audit_mode": "full"}}})
    assert (health["ready"], health["state"]) == (False, "failed")
    assert health["error"].startswith(
        "ValueError: profiles.strict.rerank_pool: Input should be greater than or equal to 0")
    # YAML reads an unquoted off as False: refused with the fix, not as a bad mode.
    with pytest.raises(ValueError, match=r"^profiles\.fast\.audit_mode is the boolean False: .*quote the mode"):
        load_profiles(Config(yaml.safe_load("profiles:\n  fast: {audit_mode: off}\n"), ROOT))
    with pytest.raises(ValueError, match=r"^profiles\.fast must be a mapping of request fields"):
        load_profiles(Config({"profiles": {"fast": "none"}}, ROOT))
    # Kept as validated: model_copy passes on exactly the type the field declares.
    health, loaded = _boot(monkeypatch, {"profiles": {"lean": {"rerank_pool": "12"}}})
    assert health["ready"] and loaded == {"lean": {"rerank_pool": 12}}


@pytest.mark.parametrize("key, value, fix", [
    ("rerank", "cross-encoder", "unknown rerank mode 'cross-encoder'; use one of " + ", ".join(RERANK_MODES)),
    ("rerank", "Lexical", "unknown rerank mode 'Lexical'"),     # spelt as GET /schema lists it, exactly
    ("lanes", [], "name at least one lane"),
    ("lanes", ["dense", ""], "expected any of " + ", ".join(LANES)),
    ("lanes", ["dense", "bm25"], "unknown lane(s) bm25"),
    ("lane_weights", {"bm25": 1.0}, "unknown lane 'bm25'"),
    ("lane_weights", {"dense": -0.5}, "must be >= 0"),
    ("gate_scorer", "logit", "unknown gate scorer 'logit'; use one of " + ", ".join(GATE_SCORERS)),
])
def test_boot_refuses_a_profile_value_every_call_would_reject(monkeypatch, key, value, fix):
    """QueryIn's types let these through, but the reranker, retrieve() or the gate would refuse
    every call that takes the profile: the boot refuses them instead, naming
    profiles.<name>.<key> and the fix, as it does any other bad config value."""
    health, _ = _boot(monkeypatch, {"profiles": {"lean": {key: value}}})
    assert (health["ready"], health["state"]) == (False, "failed")
    assert health["error"].startswith(f"ValueError: profiles.lean.{key}")
    assert fix in health["error"]


# ---- the request field and its resolution ----

def test_profile_keys_are_request_fields():
    assert isinstance(PROFILE_KEYS, frozenset)
    assert PROFILE_KEYS == set(S._RETRIEVAL_FIELDS) - {"preset", "source_file", "pages"} | {"audit_mode"}
    assert PROFILE_KEYS <= set(S.QueryIn.model_fields)     # the model every bundle is checked against
    assert "profile" not in S._RETRIEVAL_FIELDS
    for model in (S.SearchIn, S.QueryIn, S.CompareBranchIn, S.AnswerIn, S.EvidencePackIn):
        field = model.model_fields["profile"]
        assert (field.default, field.description) == (None, HELP), model.__name__
    assert "profile" not in S.CompareIn.model_fields       # per branch: the tree takes none
    # fill: what the caller set stays, and what the model lacks is left out
    assert fill({"rerank": "none", "hyde": False, "audit_mode": "off"},
                {"hyde"}, {"rerank", "hyde"}) == {"rerank": "none"}


def test_explicit_field_beats_profile(monkeypatch):
    """profile fast + rerank cross_encoder: the caller's rerank reaches search() and the rest
    of fast still applies, on every endpoint that searches. Set means sent, even at the
    field's own default (auto_preset true)."""
    seen = _install(monkeypatch)
    S.search(S.SearchIn(q="q", profile="fast", rerank="cross_encoder"))
    S.query(S.QueryIn(q="q", profile="fast", rerank="cross_encoder", retrieve_only=True))
    S.compare(S.CompareIn(q="q", branches=[S.CompareBranchIn(id="a", profile="fast", rerank="cross_encoder"),
                                           S.CompareBranchIn(id="b", profile="fast")]))
    S.evidence_pack(S.EvidencePackIn(q="q", profile="fast", rerank="cross_encoder"))
    assert [kw["rerank"] for kw in seen] == ["cross_encoder", "cross_encoder", "cross_encoder", "none",
                                             "cross_encoder"]
    assert all((kw["hyde"], kw["gate"], kw["auto_preset"]) == (False, False, False) for kw in seen)
    S.search(S.SearchIn(q="q", profile="fast", auto_preset=True))
    assert (seen[-1]["auto_preset"], seen[-1]["rerank"]) == (True, "none")
    S.search(S.SearchIn(q="q", profile="fast", rerank=None))     # an explicit null is set too:
    assert seen[-1]["rerank"] is None                              # the configured default stays


def test_own_gate_knobs_keep_a_profiles_gate_unfilled(monkeypatch):
    """gate_threshold or gate_scorer sent alone turns the gate on for the call, so a profile's
    gate: false must not switch it back off unseen. gate stays unset (the gate's own rules
    decide; with fast's rerank none that is the gate's own error), the rest of fast applies.
    An explicit null turns nothing on (RelevanceGate.is_on), so there the profile's gate fills."""
    seen = _install(monkeypatch)
    for own in ({"gate_threshold": 0.5}, {"gate_scorer": "rerank_score"}):
        echo = S.search(S.SearchIn(q="q", profile="fast", **own))["retrieval"]["profile"]
        assert seen[-1]["gate"] is None and {k: seen[-1][k] for k in own} == own, own
        assert "gate" not in echo["applied"] and echo["applied"]["rerank"] == "none", own
    for null in ({"gate_threshold": None}, {"gate_scorer": None}):
        echo = S.search(S.SearchIn(q="q", profile="fast", **null))["retrieval"]["profile"]
        assert seen[-1]["gate"] is False and echo["applied"]["gate"] is False, null


def test_endpoints_serve_the_loaded_profiles_not_the_shipped_ones(monkeypatch):
    """A config with profiles of its own, built as the lifespan builds them (so the quoted 12
    arrives as the number): every surface serves those, never the shipped names."""
    seen = _install(monkeypatch)
    monkeypatch.setitem(S._STATE, "profiles",
                        S.checked_profiles(Config({"profiles": {"lean": {"rerank_pool": "12"}}}, ROOT)))
    S.search(S.SearchIn(q="q", profile="lean"))
    assert seen[-1]["rerank_pool"] == 12 and type(seen[-1]["rerank_pool"]) is int
    assert S.schema()["profiles"] == {"lean": {"rerank_pool": 12}}
    assert S.compare_options()["dimensions"]["profile"]["branches"] == [
        {"id": "profile_lean", "label": "profile:lean", "profile": "lean"}]
    assert S.search(S.SearchIn(q="q", profile="fast"))["error"] == "Unknown profile 'fast'. Available: ['lean']"


class _NoHyDE:
    enabled = False

    @staticmethod
    def code_intent_signal(question):
        return None

    @staticmethod
    def expand_with_info(question, enabled=None):
        return question, "off"


class _EmptyRetriever:
    """tests/test_serve_api_contract.py's: what RAGPipeline.search reads, and no candidates."""
    dense_top_k = 20
    sparse_top_k = 20
    omnisearch = None
    hype_enabled = False
    lane_weights: dict = {}
    metadata_boost = True

    def retrieve(self, *args, **kwargs):
        return []


class _NoopReranker:
    """tests/test_serve_api_contract.py's."""
    mode = "cross_encoder"
    model_name = "test/reranker"
    max_length = 512
    instruction = None
    instruction_format = "prefix"

    @staticmethod
    def rerank(question, docs, top_k=None, mode=None, instruction=None):
        return docs[:top_k]

    @staticmethod
    def scoring_query(query, mode, instruction=None):
        text = (instruction or "").strip()
        if not text or mode in ("lexical", "none"):
            return query
        return f"{text}\n{query}"


def test_profile_beats_preset(monkeypatch):
    """fast's rerank none beats the code preset's rerank_mode; the preset's pools, which fast
    leaves alone, still apply. A real RAGPipeline.search over empty stand-in parts."""
    rag = RAGPipeline(retriever=_EmptyRetriever(), reranker=_NoopReranker(), hyde=_NoHyDE(),
                      generator=SimpleNamespace(), rerank_top_k=7,
                      presets={"code": {"rerank_top_k": 11, "dense_top_k": 41, "sparse_top_k": 42,
                                        "rerank_mode": "lexical"}},
                      scope_router=SimpleNamespace(detect=lambda question: None))
    monkeypatch.setattr(S, "_HISTORY", deque(maxlen=50))
    monkeypatch.setitem(S._STATE, "rag", rag)
    monkeypatch.setitem(S._STATE, "profiles", load_profiles(Config({}, ROOT)))
    echo = S.search(S.SearchIn(q="q", profile="fast", preset="code"))["retrieval"]
    assert (echo["preset"], echo["rerank_mode"]) == ("code", "none")
    assert (echo["rerank_top_k"], echo["dense_top_k"], echo["sparse_top_k"]) == (11, 41, 42)
    assert S.search(S.SearchIn(q="q", preset="code"))["retrieval"]["rerank_mode"] == "lexical"  # the preset alone


def test_no_profile_sends_exactly_the_0_32_kwargs(monkeypatch):
    """No profile named: every endpoint sends the pipeline and the generator exactly what it
    sent before profiles existed, never reads the loaded profiles, and echoes none."""
    gen = _Recorder()
    seen = _install(monkeypatch, gen)
    monkeypatch.delitem(S._STATE, "profiles")
    echoes = [S.search(S.SearchIn(q="q"))["retrieval"],
              S.query(S.QueryIn(q="q", retrieve_only=True)).retrieval,
              S.query(S.QueryIn(q="q")).retrieval,
              *[row["retrieval"] for row in S.compare(S.CompareIn(q="q", mode="query", branches=[
                  S.CompareBranchIn(id="x"), S.CompareBranchIn(id="y")]))["branches"]],
              S.answer(S.AnswerIn(q="q", docs=["a"])).retrieval,
              *S.evidence_pack(S.EvidencePackIn(q="q"))["retrieval"]]
    plain = {**{f: None for f in S._RETRIEVAL_FIELDS}, "auto_preset": True}
    # /search, retrieve_only, /query, the one search /compare's two branches share; then the
    # pack's, whose top_k and omnisearch build_evidence_pack sets itself
    assert seen == [plain] * 4 + [{**plain, "top_k": 5, "omnisearch": False}]
    assert gen.kwargs == [{"max_tokens": None}] * 4      # /query, both /compare branches, /answer
    assert [e for e in echoes if "profile" in e] == []


def test_unknown_profile_is_refused_with_the_available_names(monkeypatch):
    """Each endpoint refuses it the way it refuses an unknown preset, and nothing runs."""
    gen = _Recorder()
    seen = _install(monkeypatch, gen)
    msg = "Unknown profile 'deep'. Available: ['balanced', 'fast', 'strict']"
    assert S.search(S.SearchIn(q="q", profile="deep")) == {"error": msg, "results": [], "retrieval": {}}
    for body in (S.QueryIn(q="q", profile="deep"), S.QueryIn(q="q", profile="deep", retrieve_only=True)):
        out = S.query(body)
        assert (out.answer, out.confidence, out.sources) == (f"Bad request: {msg}", "ERROR", [])
    bad, good = S.compare(S.CompareIn(q="q", branches=[S.CompareBranchIn(id="a", profile="deep"),
                                                        S.CompareBranchIn(id="b")]))["branches"]
    assert (bad["error"], bad["retrieval_error"]) == (f"Bad branch configuration: {msg}", True)
    assert good["error"] is None
    for call in (lambda: S.evidence_pack(S.EvidencePackIn(q="q", profile="deep")),
                 lambda: S.answer(S.AnswerIn(q="q", docs=["a"], profile="deep"))):
        with pytest.raises(HTTPException) as exc:
            call()
        assert (exc.value.status_code, exc.value.detail) == (400, msg)
    assert len(seen) == 1 and gen.kwargs == []           # only /compare's good branch searched


def test_strict_reaches_generate_as_full_audit(monkeypatch):
    gen = _Recorder()
    seen = _install(monkeypatch, gen)
    S.query(S.QueryIn(q="q", profile="strict"))
    S.answer(S.AnswerIn(q="q", docs=["a"], profile="strict"))
    assert gen.kwargs == [{"max_tokens": None, "audit_mode": "full"}] * 2
    assert seen[0]["rerank_pool"] == 0                    # the full pool, sent explicitly
    S.query(S.QueryIn(q="q", profile="strict", audit_mode="gated"))      # a mode the caller sets wins
    assert gen.kwargs[-1] == {"max_tokens": None, "audit_mode": "gated"}


def test_fast_on_search_ignores_audit_mode(monkeypatch):
    """SearchIn has no audit_mode (nothing is generated), so fill leaves fast's out: search()
    gets exactly the retrieval fields, and the echo lists only what applied."""
    seen = _install(monkeypatch)
    echo = S.search(S.SearchIn(q="q", profile="fast"))["retrieval"]["profile"]
    assert set(seen[0]) == set(S._RETRIEVAL_FIELDS)
    assert {k: seen[0][k] for k in FAST_RETRIEVAL} == FAST_RETRIEVAL
    assert echo == {"name": "fast", "applied": FAST_RETRIEVAL}


def test_answer_takes_only_the_generation_keys(monkeypatch):
    """/answer runs no retrieval: of fast it takes audit_mode alone."""
    gen = _Recorder()
    seen = _install(monkeypatch, gen)
    out = S.answer(S.AnswerIn(q="q", docs=["a"], profile="fast"))
    assert gen.kwargs == [{"max_tokens": None, "audit_mode": "off"}]
    assert seen == []
    assert out.retrieval["profile"] == {"name": "fast", "applied": {"audit_mode": "off"}}


def test_evidence_pack_applies_the_profile_per_search(monkeypatch):
    seen = _install(monkeypatch)
    pack = S.evidence_pack(S.EvidencePackIn(q="q", sub_questions=["a", "b"], profile="fast"))
    assert len(seen) == 2
    assert all({k: kw[k] for k in FAST_RETRIEVAL} == FAST_RETRIEVAL for kw in seen)
    assert [r["profile"] for r in pack["retrieval"]] == [{"name": "fast", "applied": FAST_RETRIEVAL}] * 2


def test_echo_names_the_profile_and_what_it_filled(monkeypatch):
    """retrieval.profile = {name, applied}: only what the profile filled, so a field the
    caller set, or one the endpoint does not take, is not listed."""
    _install(monkeypatch)
    assert S.query(S.QueryIn(q="q", profile="balanced")).retrieval["profile"] == {
        "name": "balanced", "applied": {"rerank_pool": 40, "audit_mode": "deterministic"}}
    # retrieve_only generates nothing, so, as on /search, audit_mode is not filled, echoed or recorded
    assert S.query(S.QueryIn(q="q", profile="balanced", retrieve_only=True,
                             rerank_pool=12)).retrieval["profile"] == {
        "name": "balanced", "applied": {}}
    assert "audit_mode" not in S.history()["calls"][0]["knobs"]
    assert S.search(S.SearchIn(q="q", profile="balanced", rerank_pool=12))["retrieval"]["profile"] == {
        "name": "balanced", "applied": {}}
    named, plain = S.compare(S.CompareIn(q="q", branches=[S.CompareBranchIn(id="a", profile="balanced"),
                                                          S.CompareBranchIn(id="b")]))["branches"]
    assert named["retrieval"]["profile"] == {"name": "balanced", "applied": {"rerank_pool": 40}}
    assert "profile" not in plain["retrieval"]
    # /history records the filled body of a /search, /query or /answer, and its note says where
    S.search(S.SearchIn(q="q", profile="balanced"))
    assert S.history()["calls"][0]["knobs"]["rerank_pool"] == 40
    assert ("plus, on /search, /query and /answer, what a named profile filled "
            "(retrieval.profile.applied); a /compare entry keeps its branches as sent") in S.history()["note"]


def test_schema_and_compare_options_list_profiles(monkeypatch):
    _install(monkeypatch)
    schema = S.schema()
    assert schema["profiles"] == DEFAULT_PROFILES
    assert "an explicit request field beats the profile, which beats the preset" in schema["profile_order"]
    ends = schema["endpoints"]
    for body in (ends["POST /search"]["body"], ends["POST /query"]["body"], ends["POST /evidence_pack"]["body"],
                 ends["POST /answer"]["body"], ends["POST /compare"]["body"]["branch"]):
        assert body["profile"].startswith("str?")
    assert ("it fills the fields you omit, but not gate when you send gate_threshold or gate_scorer; an "
            "explicit null counts as set, so the preset's or the configured value applies"
            ) in ends["POST /search"]["body"]["profile"]
    branches = S.compare_options()["dimensions"]["profile"]["branches"]
    assert branches == [{"id": f"profile_{n}", "label": f"profile:{n}", "profile": n}
                        for n in ("fast", "balanced", "strict")]
    S.CompareIn(q="q", branches=branches)                # each one posts as-is


def test_compare_branches_with_the_same_resolved_knobs_share_evidence(monkeypatch):
    """The evidence cache keys on the resolved knobs, never on the profile's name; each row
    still echoes what was sent, and only its own profile."""
    seen = _install(monkeypatch)
    named, spelled, plain = S.compare(S.CompareIn(q="q", branches=[
        S.CompareBranchIn(id="named", profile="fast"),
        S.CompareBranchIn(id="spelled", **FAST_RETRIEVAL),
        S.CompareBranchIn(id="plain")]))["branches"]
    assert len(seen) == 2                     # named and spelled share one search; plain runs its own
    assert [kw["rerank"] for kw in seen] == ["none", None]   # named searched as fast, plain unset
    assert named["sources"] == spelled["sources"]
    assert named["request"] == {"id": "named", "auto_preset": True, "profile": "fast"}   # as sent
    assert named["retrieval"]["profile"] == {"name": "fast", "applied": FAST_RETRIEVAL}
    assert "profile" not in spelled["retrieval"] and "profile" not in plain["retrieval"]


def test_bench_arm_p_fast_equals_the_shipped_fast_profile():
    """M1 measured fast as the bench arm p-fast, and eval/configs.yaml is frozen after that
    run: the retrieval keys of profiles.fast must stay what was measured."""
    arm = dict(yaml.safe_load((ROOT / "eval" / "configs.yaml").read_text(encoding="utf-8"))["configs"]["p-fast"])
    arm.pop("top_k")                          # the bench's depth, not part of the profile
    assert {k: v for k, v in DEFAULT_PROFILES["fast"].items() if k in S._RETRIEVAL_FIELDS} == arm


def test_noetrix_search_schema_has_profile(live):
    tools = _tools(live.server)
    for name in ("noetrix_search", "noetrix_query"):
        assert tools[name].input_schema["properties"]["profile"]["description"] == HELP, name
        assert GUIDANCE in tools[name].description, name


def _cli(monkeypatch, cfg_data):
    """`main.py query` over a config holding `cfg_data`, the pipeline build a stand-in whose
    query() records its keywords: (run(*argv), the recorded keywords, one entry per build)."""
    import main                  # imported here, as test_bench_cli does: it configures logging
    calls, builds = [], []
    monkeypatch.setattr(main, "load_config", lambda *a, **k: Config(cfg_data, ROOT))
    monkeypatch.setattr(main, "_bootstrap_logging", lambda cfg: None)
    monkeypatch.setattr(main, "_render_answer", lambda answer: None)
    monkeypatch.setattr(RAGPipeline, "from_config", lambda cfg: builds.append(cfg) or SimpleNamespace(
        query=lambda question, **kw: calls.append(kw)))

    def run(*argv):
        main.cmd_query(main.build_parser().parse_args(["query", "q", *argv]))
    return run, calls, builds


def test_cli_profile_fills_unset_flags_and_unknown_exits_2(monkeypatch, capsys):
    run, calls, builds = _cli(monkeypatch, {})             # no profiles key: the shipped ones
    flags = {"preset": None, "top_k": None, "max_tokens": None, "audit_mode": None}
    run()
    assert calls[-1] == flags                                  # no profile: what it sent before
    run("--profile", "strict")
    assert calls[-1] == {**flags, "rerank_pool": 0, "audit_mode": "full"}
    run("--profile", "fast", "--preset", "code", "--audit-mode", "gated")
    assert calls[-1] == {**flags, **FAST_RETRIEVAL, "preset": "code", "audit_mode": "gated"}  # a flag given wins
    with pytest.raises(SystemExit) as exc:
        run("--profile", "deep")
    assert exc.value.code == 2
    assert "ERROR: Unknown profile 'deep'. Available: ['balanced', 'fast', 'strict']" in capsys.readouterr().out
    assert len(calls) == len(builds) == 3                  # the unknown name built no pipeline


def test_cli_checks_a_profile_as_the_server_does(monkeypatch):
    """`main.py query --profile` takes the bundle through the lifespan's QueryIn check: a quoted
    number :8051 boots with arrives as the number, and a value it refuses to boot with is
    refused here too, in any profile (:8051 checks them all), before the pipeline is built."""
    cfg_data = {"profiles": {"lean": {"rerank_pool": "12"}}}
    run, calls, builds = _cli(monkeypatch, cfg_data)
    run("--profile", "lean")
    assert calls[-1]["rerank_pool"] == 12 and type(calls[-1]["rerank_pool"]) is int
    cfg_data["profiles"]["lean"]["rerank_pool"] = -1
    with pytest.raises(ValueError, match=r"^profiles\.lean\.rerank_pool: Input should be greater than or equal to 0"):
        run("--profile", "lean")
    cfg_data["profiles"] = {"lean": {"rerank_pool": "12"}, "bad": {"rerank_pool": -1}}
    with pytest.raises(ValueError, match=r"^profiles\.bad\.rerank_pool: "):
        run("--profile", "lean")                           # a bad sibling refuses the run as well
    assert len(calls) == len(builds) == 1                  # neither refused run built the pipeline
