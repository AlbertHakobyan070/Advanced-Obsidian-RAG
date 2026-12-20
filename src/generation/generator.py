"""
generator.py — Grounded answer generation with inline citations.

Takes the reranked top-k docs, formats them as numbered sources, asks the LLM to
answer using ONLY those sources with [n] citations, parses out a confidence
signal, and runs the citation audit generation.audit_mode asks for: free
deterministic checks (citation_audit.py) and/or a second LLM pass that verifies
each citation is actually supported by its source.

Usage:
    from src.generation.generator import Generator
    gen = Generator.from_config(cfg, llm)
    answer = gen.generate("What is ARIMA?", reranked_docs)
    print(answer.text, answer.confidence, answer.citations)
"""
from __future__ import annotations

import collections.abc as cabc
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from src.generation.citation_audit import check, resolve_mode
from src.llm.llm_client import EmptyReplyError, LLMClient, _headroom_for, _is_claude
from src.prompts.loader import load_prompt
from src.retrieval.retriever import RetrievedDoc
from src.utils.citations import CITATION_RE, CONFIDENCE_RE, citation_numbers
from src.utils.config_loader import Config
from src.utils.logger import get_logger
from src.utils.provenance import provenance_of, provenance_rule
from src.utils.reasoning import THINK_RE, strip_reasoning
from src.utils.timing import StageTrace

log = get_logger(__name__)

# Both patterns are defined once, in src/utils/citations.py, so every reader of
# an answer (this parser, the bench's judge) uses the same rules. See that
# module for what models actually emit and why the parsers tolerate it.
_CONFIDENCE_RE = CONFIDENCE_RE
_CITATION_RE = CITATION_RE
# One definition (src/utils/reasoning.py), shared with HyDE and the decomposer; these
# names stay for the modules and tests that import them from here.
_THINK_RE = THINK_RE
_strip_reasoning = strip_reasoning
# An opening or closing source tag inside retrieved text (see Generator._format_context).
_SOURCE_TAG_RE = re.compile(r"<(/?\s*source\b)", re.IGNORECASE)
# provenance.generated_only_confidence compares levels by this order; UNKNOWN
# ranks lowest, so a cap never touches it.
_RANK = {"UNKNOWN": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
# The audit's verdicts budget. A thinking model's thinking comes on top of it, as
# its provider's thinking_headroom (LLMClient.complete).
_VERIFY_MAX_TOKENS = 500


@dataclass(frozen=True)
class StageMark:
    """What generate_stream(stage_marks=True) yields between text pieces: the next step's
    name ("checking" = the citation audit runs now). Never yielded otherwise."""
    stage: str


@dataclass
class Citation:
    """One [n] marker the answer used, resolved to the source it points at.
    `supported` stays None unless the verification pass ran and judged it."""
    number: int
    source_label: str
    chunk_id: str
    supported: bool | None = None
    note: str = ""


@dataclass
class Answer:
    """What generate() returns: the answer text with the CONFIDENCE line
    removed, that line's level (HIGH | MEDIUM | LOW, or UNKNOWN when the
    model omitted or mangled it), the citations it used and the sources it
    was given."""
    text: str
    confidence: str
    citations: list[Citation]
    sources: list[RetrievedDoc]
    verification: dict[str, Any] | None = None
    usage: dict[str, Any] | None = field(default=None)
    # Effective retrieval settings for this query (preset, top_k, hyde...),
    # filled in by RAGPipeline.query so callers can see what actually ran.
    retrieval: dict[str, Any] | None = field(default=None)
    # Wall-clock ms of this answer's own stages — generate (the LLM call),
    # parse (with the audit's free checks), and verify when it ran.
    # Retrieval's stages are in retrieval["timings"].
    timings: dict[str, Any] | None = field(default=None)
    # Why `confidence` is not the model's own level: set only when
    # provenance.generated_only_confidence capped it.
    confidence_note: str | None = None
    # The citation audit (generation.audit_mode); None when the mode is off.
    # `verification` and each citation's `supported` stay the LLM pass's own.
    audit: dict[str, Any] | None = None
    # generate_stream() only: True when the text arrived as a stream, False when it
    # came in one piece. None from generate().
    streamed: bool | None = None
    # The model that wrote the answer (a refusal fallback or a routing proxy can make
    # it another than the one asked for), and the LLMResponse's `fallback` {from, to}.
    served_model: str | None = None
    fallback: dict[str, str] | None = None
    # Why the model stopped (LLMResponse.stop_reason). "max_tokens" = the text is
    # cut off: an unfinished answer, which callers must not present as a whole one.
    stop_reason: str | None = None
    # How many of the sources given were left out of the prompt by
    # generation.max_context_chars (the lowest-ranked ones); `sources` holds only the
    # ones sent, so [n] maps to sources[n - 1]. None when no cap is set.
    sources_dropped: int | None = None


def _overall(citations: list[Citation], error: str | None) -> str:
    """audit["overall"] after the LLM pass, computed from the verdicts folded
    into the in-range `citations`: the model's own "overall" is never copied,
    since it can contradict its verdicts."""
    verdicts = [c.supported for c in citations]
    if error is None and False in verdicts:
        return "FLAG"
    if error is None and all(v is True for v in verdicts):
        return "PASS"
    return "UNKNOWN"


class Generator:
    def __init__(self, llm: LLMClient, verify_citations: bool = False,
                 provenance: dict | None = None, label_generated: bool = False,
                 generated_only_cap: str | None = None, audit_mode: str | None = None,
                 audit_min_coverage: float = 0.5, audit_timeout_s: float = 45,
                 max_context_chars: int | None = None):
        if generated_only_cap not in (None, "MEDIUM", "LOW"):
            raise ValueError(
                f"provenance.generated_only_confidence must be null, MEDIUM or LOW, "
                f"got {generated_only_cap!r}: fix it in config.yaml")
        if (isinstance(audit_min_coverage, bool) or not isinstance(audit_min_coverage, (int, float))
                or not 0 <= audit_min_coverage <= 1):
            raise ValueError(
                f"generation.audit.min_coverage must be a number from 0 to 1, "
                f"got {audit_min_coverage!r}: fix it in config.yaml")
        if (isinstance(audit_timeout_s, bool) or not isinstance(audit_timeout_s, (int, float))
                or not 0 < audit_timeout_s < float("inf")):
            raise ValueError(
                f"generation.audit.timeout_s must be a finite number of seconds greater than 0, "
                f"got {audit_timeout_s!r}: fix it in config.yaml")
        if max_context_chars is not None and (isinstance(max_context_chars, bool)
                                              or not isinstance(max_context_chars, int)
                                              or max_context_chars < 1):
            raise ValueError(
                f"generation.max_context_chars must be null or a whole number of characters "
                f"greater than 0, got {max_context_chars!r}: fix it in config.yaml")
        self.llm = llm
        self.verify_citations = verify_citations
        # A bad mode, or one verify_citations contradicts, fails here: at startup.
        self.audit_mode = resolve_mode(audit_mode, verify_citations)
        self.audit_min_coverage = audit_min_coverage
        self.audit_timeout_s = audit_timeout_s
        self.max_context_chars = max_context_chars
        self.provenance = provenance or {}
        self.label_generated = label_generated
        self.generated_only_cap = generated_only_cap
        self._gen_prompt = load_prompt("generation")
        self._verify_prompt = load_prompt("verify")

    @classmethod
    def from_config(cls, cfg: Config, llm: LLMClient) -> "Generator":
        return cls(
            llm=llm,
            verify_citations=cfg.get("generation.verify_citations", False),
            provenance=provenance_rule(cfg),
            label_generated=bool(cfg.get("provenance.label_generated", False)),
            generated_only_cap=cfg.get("provenance.generated_only_confidence"),
            audit_mode=cfg.get("generation.audit_mode"),
            audit_min_coverage=cfg.get("generation.audit.min_coverage", 0.5),
            audit_timeout_s=cfg.get("generation.audit.timeout_s", 45),
            max_context_chars=cfg.get("generation.max_context_chars"),
        )

    # ---- context formatting ----

    @staticmethod
    def _source_label(meta: dict, fallback: str = "") -> str:
        """
        Build a human-useful citation label from chunk metadata.
          PDF books -> "Goodfellow Deep Learning › Chapter 6: Deep Feedforward, p.206"
          Notes     -> "Natural Language Processing › Vanishing Gradients"
        Falls back to the retriever's label, then filename, then a generic tag.
        Works for unknown-course book chunks too (uses the book filename + page,
        not the bare domain), which is the whole point of the fix.
        """
        def clip(s: Any, n: int) -> str:
            s = str(s)
            return s if len(s) <= n else s[: n - 1].rstrip() + "…"

        meta = meta or {}
        ft = str(meta.get("file_type", "")).lower()
        fname = meta.get("filename") or meta.get("source_file") or ""

        # Live-vault hits (Omnisearch lane): not in the index yet — say so.
        if meta.get("live"):
            return f"{clip(Path(str(fname)).stem if fname else 'note', 50)} (live vault)"

        if ft == "pdf":
            label = clip(fname, 55) if fname else (fallback or "source")
            chapter = str(meta.get("chapter") or "").strip()
            if chapter and chapter.lower() not in str(fname).lower():
                label += f" › {clip(chapter, 45)}"
            page = meta.get("page_start") or meta.get("page")
            if page:
                label += f", p.{page}"
            return label

        # notes / markdown: course + heading (handle the key drift across loaders)
        course = str(meta.get("course_name") or meta.get("course")
                     or meta.get("course_code") or "").strip()
        if course.lower() == "unknown":
            course = ""
        heading = str(meta.get("heading") or "").strip()
        parts = [p for p in (course, heading) if p]
        if len(parts) == 2 and parts[0].lower() == parts[1].lower():
            parts = parts[:1]
        if parts:
            return " › ".join(clip(p, 50) for p in parts)
        return clip(fname, 55) if fname else (fallback or "note")

    @staticmethod
    def _format_context(docs: list[RetrievedDoc], generated: frozenset = frozenset()) -> str:
        """Numbered sources, each inside its own <source id="n" label="..."> element.

        Retrieved text is untrusted data: a fetched web page, an OCR'd PDF or a live
        note can carry instructions, or fake the next source's header. The delimiters
        make the boundary explicit (the prompts say text inside them is data, never
        instructions), and a `<source` / `</source` inside a chunk or its label is
        escaped so no chunk can close its own element or open another. A doc whose id
        is in `generated` says so in its label, so the model can weigh an LLM-written
        summary below a primary source."""
        return "\n\n".join(Generator._source_block(i, d, generated)
                           for i, d in enumerate(docs, start=1))

    @staticmethod
    def _source_block(i: int, d: RetrievedDoc, generated: frozenset = frozenset()) -> str:
        """Source `i` as _format_context writes it."""
        label = Generator._source_label(d.metadata, getattr(d, "source_label", ""))
        if d.id in generated:
            label += "; generated, not a primary source"
        label = _SOURCE_TAG_RE.sub(r"&lt;\1", label).replace('"', "'").replace("\n", " ")
        text = _SOURCE_TAG_RE.sub(r"&lt;\1", d.text.strip())
        return f'<source id="{i}" label="{label}">\n{text}\n</source>'

    def _fit(self, docs: list[RetrievedDoc], generated: frozenset) -> list[RetrievedDoc]:
        """The sources the prompt carries: all of them unless generation.max_context_chars
        is set. Then, in rank order, as many as keep the context (_format_context's
        whole text) within it: retrieval can hand over a page-sized chunk or a deep
        top_k, and every one of them went into the prompt. The first source is always
        sent, its text cut to fit if it alone is over (a cap below its own header
        leaves only the header). Numbering is unchanged: the ones left out are the last."""
        cap = self.max_context_chars
        if cap is None:
            return docs
        sent: list[RetrievedDoc] = []
        size = -2                                   # the first block has no "\n\n" before it
        for i, d in enumerate(docs, start=1):
            size += 2 + len(self._source_block(i, d, generated))
            if size > cap:
                if not sent:
                    text = d.text.strip()
                    sent.append(replace(d, text=text[:max(len(text) - (size - cap), 0)]))
                    log.warning("source 1 alone is over generation.max_context_chars (%d): "
                                "it is sent cut to fit", cap)
                break
            sent.append(d)
        if len(sent) < len(docs):
            log.warning("generation.max_context_chars (%d) left %d of %d sources out of the prompt",
                        cap, len(docs) - len(sent), len(docs))
        return sent

    # ---- main ----

    def generate(
        self, query: str, docs: list[RetrievedDoc],
        max_tokens: int | None = None, audit_mode: str | None = None,
    ) -> Answer:
        """Answer `query` from `docs` only, numbered [1..n] in the order given.

        No docs -> a fixed LOW-confidence "nothing relevant" answer, and the
        LLM is never called. Otherwise: one completion, <think> blocks
        stripped, the CONFIDENCE line parsed out of the text, citations
        resolved against `docs`, then the citation audit: `audit_mode` for
        this call, else the configured mode (citation_audit.py). A failing
        generation call raises, and so does a reply with no answer text in it
        (EmptyReplyError); only the audit's LLM pass is fail-soft, and
        its failure is reported in `audit["error"]`. An answer the model
        stopped at max_tokens comes back with stop_reason "max_tokens": cut
        off, for the caller to mark as such."""
        # The per-call mode beats the configured one; a bad one raises before any LLM call.
        mode = self.audit_mode if audit_mode is None else resolve_mode(audit_mode, False)
        if not docs:
            return self._nothing_relevant()

        tr = StageTrace()
        prompt, generated, sent = self._prompt(query, docs)
        with tr.span("generate"):
            # max_tokens None = the client's configured default (generation.max_tokens).
            resp = self.llm.complete(**prompt, max_tokens=max_tokens)
        return self._answer(resp, sent, generated, mode, tr, dropped=len(docs) - len(sent))

    def generate_stream(
        self, query: str, docs: list[RetrievedDoc],
        max_tokens: int | None = None, audit_mode: str | None = None,
        stage_marks: bool = False,
    ) -> cabc.Generator[str | StageMark, None, Answer]:
        """generate() with the answer text yielded as it arrives (POST /query/stream).
        It RETURNS the Answer generate() builds from that same text: same parsing,
        citations, confidence and audit (`ans = yield from gen.generate_stream(...)`),
        with `streamed` set. A client without stream(), or one whose provider is
        marked `stream: false`, answers through complete(): its whole text is
        yielded once and `streamed` is False. No docs: nothing is yielded."""
        mode = self.audit_mode if audit_mode is None else resolve_mode(audit_mode, False)
        if not docs:
            answer = self._nothing_relevant()
            answer.streamed = False
            return answer

        tr = StageTrace()
        prompt, generated, sent = self._prompt(query, docs)
        streams = bool(callable(getattr(self.llm, "stream", None))
                       and getattr(self.llm, "streams", True))
        with tr.span("generate"):
            if streams:
                resp = yield from self.llm.stream(**prompt, max_tokens=max_tokens)
            else:
                resp = self.llm.complete(**prompt, max_tokens=max_tokens)
                yield resp.text
        if stage_marks and mode != "off":
            yield StageMark("checking")          # the audit below can take an LLM call
        answer = self._answer(resp, sent, generated, mode, tr, dropped=len(docs) - len(sent))
        answer.streamed = streams
        return answer

    @staticmethod
    def _nothing_relevant() -> Answer:
        """The fixed answer when no source reached the generator; no LLM call."""
        return Answer(
            text="Your notes don't contain anything relevant to this question.",
            confidence="LOW",
            citations=[],
            sources=[],
            timings={},
        )

    def _prompt(self, query: str, docs: list[RetrievedDoc]
                ) -> tuple[dict[str, str], frozenset, list[RetrievedDoc]]:
        """The generation prompt over `docs`, the ids of the generated ones among them,
        and the sources it carries (_fit: all of `docs` unless a context cap is set)."""
        generated: frozenset = frozenset()
        if self.label_generated or self.generated_only_cap:
            generated = frozenset(d.id for d in docs
                                  if provenance_of(d.metadata, self.provenance) == "generated")
        labelled = generated if self.label_generated else frozenset()
        sent = self._fit(docs, labelled)
        context = self._format_context(sent, labelled)
        return {"system": self._gen_prompt["system"],
                "user": self._gen_prompt["user"].format(query=query, context=context)}, generated, sent

    def _answer(self, resp: Any, docs: list[RetrievedDoc], generated: frozenset, mode: str,
                tr: StageTrace, dropped: int = 0) -> Answer:
        """The Answer for one completion: the single post-processing path of
        generate() and generate_stream(). `docs` are the sources the prompt carried;
        `dropped` the ones generation.max_context_chars left out."""
        cap = self.generated_only_cap
        with tr.span("parse"):
            raw = resp.text
            raw = _strip_reasoning(raw)

            confidence = self._extract_confidence(raw)
            clean_text = _CONFIDENCE_RE.sub("", raw).strip()
            if not clean_text:
                # Only reasoning, or only the label: the client saw text, the reader would
                # see a blank answer (marked HIGH, for a lone label).
                cut = getattr(resp, "stop_reason", None) == "max_tokens"
                raise EmptyReplyError(
                    f"{getattr(resp, 'model', None) or getattr(self.llm, 'model', 'the model')} wrote "
                    f"no answer text, only reasoning or a confidence line"
                    + (": it stopped at max_tokens, so raise max_tokens" if cut else ""))
            citations = self._extract_citations(clean_text, docs)
            audit = None if mode == "off" else {
                "mode": mode, **check(clean_text, docs, self.audit_min_coverage),
                "escalated": False, "overall": None, "error": None}

        answer = Answer(
            text=clean_text,
            confidence=confidence,
            citations=citations,
            sources=docs,
            usage=resp.usage,
            audit=audit,
            # getattr: a stand-in client's reply may carry none of these.
            served_model=getattr(resp, "model", None),
            fallback=getattr(resp, "fallback", None),
            stop_reason=getattr(resp, "stop_reason", None),
            sources_dropped=None if self.max_context_chars is None else dropped,
        )
        if answer.stop_reason == "max_tokens":
            log.warning("the answer stopped at max_tokens: it is cut off")
        # The model's own level is about its sources' support, not their origin:
        # an answer resting only on LLM-written summaries is capped, and says so.
        if (cap and citations and all(c.chunk_id in generated for c in citations)
                and _RANK[confidence] > _RANK[cap]):
            answer.confidence = confidence = cap
            answer.confidence_note = f"capped at {cap}: every cited source is generated"

        # The LLM pass: full audits every cited answer, gated only a flagged one.
        if citations and (mode == "full" or (mode == "gated" and audit["flagged"])):
            with tr.span("verify"):
                answer.verification = self._verify(clean_text, docs, citations, audit)
            audit["escalated"] = True
            audit["overall"] = _overall(citations, audit["error"])
        answer.timings = tr.timings()

        log.info(
            "generated answer: %d chars, confidence=%s, %d citations",
            len(clean_text), confidence, len(citations),
        )
        return answer

    # ---- parsing helpers ----

    @staticmethod
    def _extract_confidence(text: str) -> str:
        # The LAST label: the prompt puts it after the answer, so an earlier match is
        # quoted text (a source's own "Confidence: Low") or a model restating it.
        found = _CONFIDENCE_RE.findall(text)
        return found[-1].upper() if found else "UNKNOWN"

    @staticmethod
    def _extract_citations(text: str, docs: list[RetrievedDoc]) -> list[Citation]:
        # Code the answer quotes is skipped: `x[0]` in it is indexing, not a citation.
        used = sorted(set(citation_numbers(text)))
        citations = []
        for n in used:
            # An out-of-range marker (a [9] against 7 sources) is dropped
            # here without a trace; eval/bench/judge.py re-reads every marker
            # in the text and never lets one past the sources count as support.
            if 1 <= n <= len(docs):
                d = docs[n - 1]
                citations.append(
                    Citation(
                        number=n,
                        source_label=Generator._source_label(
                            d.metadata, getattr(d, "source_label", "")
                        ),
                        chunk_id=d.id,
                    )
                )
        return citations

    # ---- citation verification (second LLM pass) ----

    def _verify(
        self, answer_text: str, docs: list[RetrievedDoc], citations: list[Citation],
        audit: dict[str, Any],
    ) -> dict[str, Any]:
        """The audit's LLM pass. Fail-soft by design: the answer survives a
        failed pass, which returns an UNKNOWN verification and says why in
        audit["error"]."""
        context = self._format_context(docs)
        try:
            resp = self.llm.complete(
                system=self._verify_prompt["system"],
                user=self._verify_prompt["user"].format(answer=answer_text, context=context),
                temperature=0.0,
                max_tokens=_VERIFY_MAX_TOKENS,
                timeout=self.audit_timeout_s,       # per attempt: the SDK still retries
            )
            # Stripped first: a <think> block's own braces would start the JSON slice.
            data = self._parse_json(_strip_reasoning(resp.text))
            if not data and getattr(resp, "stop_reason", None) == "max_tokens":
                raise ValueError(f"the verdict reply was cut off at max_tokens {self._verdict_room()}")
            if not data:
                raise ValueError("no parseable JSON object in the verdict reply")

            # Fold verdicts back into the Citation objects
            # Keyed as strings: a model may write the number as 1 or as "1".
            verdict_map = {str(v.get("citation")): v for v in data.get("verdicts", [])}
            for c in citations:
                v = verdict_map.get(str(c.number))
                if v:
                    s = v.get("supported", False)
                    if isinstance(s, str):          # a quoted boolean from an off-format model
                        c.supported = {"true": True, "false": False}.get(s.strip().lower())   # None: unreadable
                    else:
                        c.supported = bool(s)
                    c.note = str(v.get("note", ""))
            return data
        except Exception as e:
            log.warning("citation verification failed: %s", e)
            audit["error"] = f"{type(e).__name__}: {e}"
            return {"overall": "UNKNOWN", "verdicts": []}

    def _verdict_room(self) -> str:
        """The budget a verdict reply ran out of, and the settings that give it more:
        thinking_headroom exists only on a providers: entry, effort is Claude's."""
        llm = self.llm
        model = str(getattr(llm, "model", ""))
        backend = getattr(llm, "backend", None)
        extra = _headroom_for(model, getattr(llm, "thinking_headroom", 0) or 0)
        room = f"{_VERIFY_MAX_TOKENS} for the verdicts" + (
            f" plus {extra} of thinking_headroom" if extra else "")
        knobs = []
        if backend and backend not in LLMClient.RESERVED_PROVIDERS:
            knobs.append(f"raise providers.{backend}.thinking_headroom")
        if _is_claude(model):
            knobs.append("lower the effort")
        return f"({room}): " + (" or ".join(knobs) if knobs else
                                "only a providers: entry's thinking_headroom adds room")

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        text = text.strip()
        # Strip accidental markdown fences
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
        # Grab the outermost {...}
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
