"""Generation hardening (codebase review, 0.35.3):

- citation markers inside quoted code are indexing, not citations, and a malformed fence
  or a bracketed aside never hides a real one;
- a CONFIDENCE label counts only where a label can start (a line, a bullet, after a
  sentence's end in any script the vault has, after a dash), and the last one wins;
- inline reasoning is stripped the same way by the generator, HyDE and the decomposer,
  and only at the start of a reply: a tag later in the text is content;
- LLM calls carry a bounded timeout and retry budget, HyDE's a short one with no retry,
  decompose's a short one that keeps the client's retries;
- an OpenAI-compatible reply that is empty, refused, filtered or a tool call is an error;
- generation.max_context_chars caps the sources a prompt carries, and unset changes nothing.

Offline: fake SDK objects, no network.
"""
from types import SimpleNamespace as NS

import pytest

from src.generation.generator import Generator, _strip_reasoning
from src.llm import llm_client
from src.llm.llm_client import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT_S, LLMClient, RefusalError
from src.retrieval.decompose import Decomposer, parse_subqueries
from src.retrieval.hyde import HyDE
from src.retrieval.retriever import RetrievedDoc
from src.utils.citations import citation_numbers
from src.utils.config_loader import Config


def _docs(n):
    return [RetrievedDoc(id=f"c{i}", text=f"source {i}", metadata={"filename": f"f{i}.md"})
            for i in range(1, n + 1)]


# ---- citations ----------------------------------------------------------------------------

def test_markers_inside_code_are_not_citations():
    text = ("Index the first score with `scores[0]` [1].\n\n```python\nx = arr[2]\ny = df[[3]]\n```\n"
            "Then plot it [2].")
    assert citation_numbers(text) == [1, 2]
    assert [c.number for c in Generator._extract_citations(text, _docs(3))] == [1, 2]


def test_a_double_bracketed_number_is_not_a_citation():
    assert citation_numbers("R lists: lst[[2]] gives the element [1].") == [1]


def test_the_citation_audit_does_not_flag_code_indexing_as_out_of_range():
    from src.generation.citation_audit import check
    out = check("Use `scores[0]` to read it [1].", _docs(1), 0.0)
    assert out["dropped_markers"] == [] and "out_of_range" not in out["reasons"]


@pytest.mark.parametrize("text, expected", [
    # An unclosed fence is not code: matched to the end of the text it took every marker
    # after it. Its own a[1] counts now, as it did before code was skipped at all:
    # over-counting a malformed fence beats losing the answer's citations.
    ("Code:\n```python\nx = a[1]\nThen per [2] and [3].", [1, 2, 3]),
    ("Point A [1].\n\n~~~\n\nPoint B [2] and [3].", [1, 2, 3]),      # a ~~~ divider, not a fence
    ("Type ``` to open a fence [1], then [2].", [1, 2]),              # a fence starts a line
    ("[as lecture 3 says [2]] and [4]", [2, 4]),                      # a marker ending an aside
    ("R: x[[2]] then [1]", [1]),                                      # [[n]] stays refused
])
def test_a_malformed_fence_or_a_bracketed_aside_never_hides_a_marker(text, expected):
    assert citation_numbers(text) == expected


def test_the_audit_does_not_call_an_answer_with_an_unclosed_fence_uncited():
    from src.generation.citation_audit import check
    out = check("Per the notes [1]:\n```python\nmodel.fit(X)\nThat is all [2].", _docs(2), 0.0)
    assert "uncited" not in out["reasons"] and out["uncited"] is False


# ---- confidence ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Its confidence: low values mean doubt [1].\n\nCONFIDENCE: HIGH", "HIGH"),
    ("A classifier's confidence: high scores dominate [1].", "UNKNOWN"),
    ("The answer [1]. CONFIDENCE: MEDIUM", "MEDIUM"),                 # same line, after a sentence
    ("The source says\nConfidence: Low\n\nAnswer [1].\n\nCONFIDENCE: HIGH", "HIGH"),   # last wins
])
def test_confidence_is_read_only_where_a_label_can_start(text, expected):
    assert Generator._extract_confidence(text) == expected


def test_prose_that_says_confidence_stays_in_the_answer(tmp_path):
    class LLM:
        provider, model, backend = "openai", "m", "m"

        def complete(self, **kw):
            return NS(text="Its confidence: low values mean doubt [1].\n\nCONFIDENCE: HIGH", usage=None)
    gen = Generator.from_config(Config({}, tmp_path), LLM())
    ans = gen.generate("q", _docs(1))
    assert ans.confidence == "HIGH" and ans.text == "Its confidence: low values mean doubt [1]."


# Labels a model writes that the start rule must still see (critic's probe, S2): each one
# read as UNKNOWN and left standing in the answer. The Armenian demo vault ends its
# sentences with ։ (U+0589).
LABELS = [
    ("Պատասխան [1]։ CONFIDENCE: HIGH", "HIGH", "Պատասխան [1]։"),
    ("答案［1］ CONFIDENCE: HIGH", "HIGH", "答案［1］"),
    ("答案【1】！ CONFIDENCE: HIGH", "HIGH", "答案【1】！"),
    ("Answer [1].\n\n- CONFIDENCE: HIGH", "HIGH", "Answer [1]."),
    ("Answer [1].\n\n> CONFIDENCE: MEDIUM", "MEDIUM", "Answer [1]."),
    ("Answer [1] — Confidence: High", "HIGH", "Answer [1] —"),   # the dash is the text's
]


@pytest.mark.parametrize("text, level, kept", LABELS)
def test_a_label_after_any_sentence_end_a_bullet_or_a_dash_is_read_and_cut(tmp_path, text, level, kept):
    assert Generator._extract_confidence(text) == level

    class LLM:
        provider, model, backend = "openai", "m", "m"

        def complete(self, **kw):
            return NS(text=text, usage=None)
    ans = Generator.from_config(Config({}, tmp_path), LLM()).generate("q", _docs(1))
    assert (ans.confidence, ans.text) == (level, kept)
    assert [c.number for c in ans.citations] == [1]


@pytest.mark.parametrize("text", [
    "Its self-confidence: low after the exam [1].",     # a hyphen joins words: not a dash
    "Scores near the confidence: high threshold [1].",
])
def test_prose_still_is_not_a_label_after_the_wider_start_rule(text):
    assert Generator._extract_confidence(text) == "UNKNOWN"


# ---- reasoning ----------------------------------------------------------------------------

@pytest.mark.parametrize("raw, kept", [
    ("<think>a</think>Answer [1].", "Answer [1]."),
    (" \n<THINK>a</THINK>\n\nAnswer [1].", "Answer [1]."),            # after leading whitespace
    ("<think>never closed </thi", ""),                                # cut off while thinking
    ("reasoning the template opened</think>Answer [1].", "Answer [1]."),
    ("Before <think>x</think> after [1].", "Before  after [1]."),     # a bare block, wherever it is
    ("No reasoning at all.", "No reasoning at all."),
])
def test_reasoning_is_stripped_whatever_shape_it_comes_in(raw, kept):
    assert _strip_reasoning(raw) == kept


@pytest.mark.parametrize("raw, kept", [
    # A lone tag after the start, or one quoted in a code span, is content (N4):
    # AI-engineering notes quote these tags, and each case below lost the text before or
    # after the quote, or between two quoted tags.
    ("R1 writes a `<think>` block [1] before answering [2].", None),
    ("The block ends at `</think>` [2]; then the answer [3].", None),
    ("Lead-in. <think>never closed </thi", None),
    ("DeepSeek-R1 thinks between `<think>` and `</think>` [1], then answers [2].", None),
    # after the reply's own reasoning, the answer may quote the tags too
    ("<think>a</think>The block ends at </think>, then [3].", "The block ends at </think>, then [3]."),
    ("<think>a</think>b</think>Answer", "b</think>Answer"),
    # a template-opened reply whose reasoning quotes the tag still ends at its own close
    ("I must not write `</think>` early. Done.</think>Answer [1].", "Answer [1]."),
])
def test_a_reasoning_tag_after_the_start_of_the_reply_is_content(raw, kept):
    assert _strip_reasoning(raw) == (raw if kept is None else kept)


def test_decompose_reads_past_a_bracket_inside_reasoning():
    assert parse_subqueries('<think>maybe [x]?</think>["alpha part", "beta part"]', "q", 3) \
        == ["alpha part", "beta part"]


def test_hyde_never_caches_reasoning_as_a_draft(tmp_path):
    from src.retrieval.hyde_cache import HydeCache

    class LLM:
        model = "m"

        def complete(self, **kw):
            return NS(text="<think>let me think</think>ARIMA models a series.")
    hyde = HyDE(LLM(), enabled=True, cache=HydeCache(tmp_path / "h.sqlite"))
    text, status = hyde.expand_with_info("What is ARIMA?")
    assert status == "miss" and "think" not in text and text.endswith("ARIMA models a series.")


# ---- timeouts -----------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_sdk_clients_are_built_with_a_bounded_timeout_and_retries(kind):
    pytest.importorskip(kind)
    llm = LLMClient(provider=kind, model="m", api_key="x", base_url="http://127.0.0.1:9")
    assert (llm._client.timeout, llm._client.max_retries) == (DEFAULT_TIMEOUT_S, DEFAULT_MAX_RETRIES)


def test_a_provider_entry_and_the_role_set_their_own_budget():
    pytest.importorskip("openai")
    spec = {"kind": "openai", "base_url": "http://127.0.0.1:9/v1", "model": "m",
            "timeout_s": 60, "max_retries": 0}
    llm = LLMClient.from_config(Config({"providers": {"p": spec}, "generation": {"provider": "p"}}, "."))
    assert (llm._client.timeout, llm._client.max_retries) == (60.0, 0)
    llm = LLMClient.from_config(Config({"providers": {"p": spec},
                                        "generation": {"provider": "p", "timeout_s": 15}}, "."))
    assert llm._client.timeout == 15.0                       # the role wins
    with pytest.raises(ValueError, match="providers.p.max_retries"):
        LLMClient.from_config(Config({"providers": {"p": {**spec, "max_retries": -1}},
                                      "generation": {"provider": "p"}}, "."))


def test_hyde_asks_for_one_short_attempt_and_decompose_keeps_the_retries():
    # HyDE falls back to the raw query, so one attempt is enough. Decompose has no
    # fallback: a failure fails the query, so a transient 429, 5xx or reset must get the
    # client's retry (S3); only its timeout is short.
    pytest.importorskip("openai")
    seen = []
    llm = LLMClient(provider="openai", model="m", api_key="x", base_url="http://127.0.0.1:9/v1")

    def create(**kw):
        return NS(choices=[NS(message=NS(content='["a b", "c d"]'), finish_reason="stop")],
                  usage=None, model="m")
    llm._client = NS(with_options=lambda **kw: seen.append(kw) or NS(chat=NS(completions=NS(create=create))))
    HyDE(llm, enabled=True).expand("What is ARIMA?")
    Decomposer(llm, enabled=True).split("alpha and beta?")
    assert seen == [{"timeout": 20.0, "max_retries": 0}, {"timeout": 30.0}]


# ---- OpenAI-compatible replies ------------------------------------------------------------

def _openai_reply(**resp):
    pytest.importorskip("openai")
    llm = LLMClient(provider="openai", model="m", api_key="x", base_url="http://127.0.0.1:9/v1")
    llm._client = NS(chat=NS(completions=NS(create=lambda **kw: NS(usage=None, model="m", **resp))))
    return llm


@pytest.mark.parametrize("resp, error, match", [
    ({"choices": []}, "EmptyReplyError", "no choices"),
    ({"choices": [NS(message=NS(content=None, refusal="I can't help"), finish_reason="stop")]},
     "RefusalError", "declined"),
    ({"choices": [NS(message=NS(content="", refusal=None), finish_reason="content_filter")]},
     "RefusalError", "content filter"),
    ({"choices": [NS(message=NS(content=None, refusal=None), finish_reason="tool_calls")]},
     "EmptyReplyError", "tool call"),
    ({"choices": [NS(message=NS(content="", refusal=None), finish_reason="length")]},
     "EmptyReplyError", "max_tokens"),
    ({"choices": [NS(message=NS(content="  ", refusal=None), finish_reason="stop")]},
     "EmptyReplyError", "empty reply"),
])
def test_a_reply_that_is_not_an_answer_is_an_error(resp, error, match):
    # EmptyReplyError is a RuntimeError: a caller that re-asks (the knowledge-map steps)
    # can tell "the model wrote nothing" from a failed request.
    error = getattr(llm_client, error)
    assert issubclass(error, RuntimeError)
    with pytest.raises(error, match=match):
        _openai_reply(**resp).complete("s", "u")


def test_an_ordinary_reply_still_comes_back():
    out = _openai_reply(choices=[NS(message=NS(content="Answer [1].", refusal=None),
                                    finish_reason="stop")]).complete("s", "u")
    assert (out.text, out.stop_reason) == ("Answer [1].", "end_turn")


# ---- generation.max_context_chars (GEN-2) -------------------------------------------------

class _Recorder:
    """Answers every call with one reply and keeps each prompt's user text."""
    provider, model, backend = "openai", "m", "m"

    def __init__(self, reply="One [1], two [2], three [3].\n\nCONFIDENCE: HIGH"):
        self.reply, self.users = reply, []

    def complete(self, **kw):
        self.users.append(kw["user"])
        return NS(text=self.reply, usage=None)


def _sized(n, size):
    return [RetrievedDoc(id=f"c{i}", text=str(i) * size, metadata={"filename": f"f{i}.md"})
            for i in range(1, n + 1)]


def _capped(tmp_path, cap):
    llm = _Recorder()
    return Generator.from_config(Config({"generation": {"max_context_chars": cap}}, tmp_path), llm), llm


def _ask(gen, docs, stream):
    if not stream:
        return gen.generate("q", docs)
    it = gen.generate_stream("q", docs)
    while True:
        try:
            next(it)
        except StopIteration as stop:
            return stop.value


def test_without_a_context_cap_the_prompt_is_exactly_todays(tmp_path):
    docs = _sized(4, 300)
    gen, llm = _capped(tmp_path, None)
    ans = gen.generate("q", docs)
    assert llm.users == [gen._gen_prompt["user"].format(query="q", context=Generator._format_context(docs))]
    assert ans.sources == docs and ans.sources_dropped is None
    # a cap the whole context fits under sends the same prompt and drops nothing
    roomy, roomy_llm = _capped(tmp_path, len(Generator._format_context(docs)))
    assert roomy.generate("q", docs).sources_dropped == 0 and roomy_llm.users == llm.users


@pytest.mark.parametrize("stream", [False, True])
def test_a_context_cap_drops_the_lowest_ranked_sources_and_says_how_many(tmp_path, stream):
    docs = _sized(4, 300)
    gen, llm = _capped(tmp_path, len(Generator._format_context(docs[:2])) + 50)   # two fit, three do not
    ans = _ask(gen, docs, stream)
    assert llm.users == [gen._gen_prompt["user"].format(query="q", context=Generator._format_context(docs[:2]))]
    assert ans.sources == docs[:2] and ans.sources_dropped == 2
    # the numbers map to the sources sent: [3] names one the model never got
    assert [(c.number, c.chunk_id) for c in ans.citations] == [(1, "c1"), (2, "c2")]


def test_a_first_source_over_the_cap_alone_is_sent_cut_to_fit(tmp_path):
    docs = _sized(2, 5000)
    gen, llm = _capped(tmp_path, 1000)
    ans = gen.generate("q", docs)
    sent = Generator._format_context(ans.sources)
    assert len(sent) <= 1000 and ans.sources_dropped == 1 and len(ans.sources) == 1
    assert ans.sources[0].id == "c1" and docs[0].text.startswith(ans.sources[0].text)
    assert len(ans.sources[0].text) > 900
    assert llm.users == [gen._gen_prompt["user"].format(query="q", context=sent)]


@pytest.mark.parametrize("bad", [0, -5, 2.5, "lots", True])
def test_a_bad_context_cap_fails_at_startup(tmp_path, bad):
    with pytest.raises(ValueError, match=r"generation\.max_context_chars"):
        _capped(tmp_path, bad)
