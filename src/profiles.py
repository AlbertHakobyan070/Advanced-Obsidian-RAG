"""Execution profiles: named bundles of request fields, picked per call.

A profile says how much work to spend; a preset says what shape the question has.
Per call: an explicit request field > profile > preset > the configured defaults.
A profile is resolved at the request edge (serve_api's handlers, `main.py query`):
its entries become request fields the caller left unset, so the pipeline never
learns that profiles exist.
"""
from __future__ import annotations

import re
from typing import Any

# The request fields a profile may set: serve_api._RETRIEVAL_FIELDS minus the
# question's own shape and scope (preset, source_file, pages), plus the generation
# knob audit_mode. A literal, so this module imports nothing from serve_api;
# tests/test_profiles.py holds it equal to serve_api.
PROFILE_KEYS = frozenset({
    "auto_preset", "top_k", "dense_top_k", "sparse_top_k",
    "hyde", "omnisearch", "parent_context", "neighbor_context", "hype",
    "rerank", "rerank_instruction", "lane_weights", "lanes", "metadata_boost",
    "scope_lanes", "gate", "gate_threshold", "gate_scorer", "max_per_file", "decompose",
    "generated_mode", "rerank_pool", "audit_mode",
})

# The shipped `profiles:` block of config.example.yaml and config.yaml, and what a
# config without one gets.
DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "fast": {"rerank": "none", "auto_preset": False, "hyde": False, "decompose": False,
             "gate": False, "omnisearch": False, "hype": False, "audit_mode": "off"},
    "balanced": {"rerank_pool": 40, "audit_mode": "deterministic"},
    "strict": {"rerank_pool": 0, "audit_mode": "full"},
}

_MISSING = object()
# A name becomes GET /compare/options' branch id profile_<name>, which POST /compare takes
# only as 1-64 of [A-Za-z0-9_.-]: 56 + len("profile_").
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,56}")


def load_profiles(cfg) -> dict[str, dict]:
    """The configured profiles, each a fresh dict. A config with no `profiles` key gets
    DEFAULT_PROFILES (an install whose config predates 0.33, and every public install
    built from its own config.yaml, must accept the names the skills teach); an explicit
    `profiles: {}` means none. Raises ValueError naming the profile and the key; the
    values themselves are checked against the request model by serve_api's lifespan."""
    raw = cfg.get("profiles", _MISSING)
    if raw is _MISSING:
        raw = DEFAULT_PROFILES
    if not isinstance(raw, dict):
        raise ValueError(f"profiles must be a mapping of profile name -> request fields, got {raw!r}: "
                         "fix it in config.yaml (profiles: {} for none)")
    profiles = {}
    for name, bundle in raw.items():
        if not (isinstance(name, str) and _NAME.fullmatch(name)):
            raise ValueError(
                f"profiles.{name}: a profile name must be a string of 1-56 letters, digits, _ . or - "
                f"(GET /compare/options makes it the branch id profile_<name>), got {name!r}; YAML "
                "reads an unquoted 1 or on as a number or a boolean, so quote it, or rename it")
        if not isinstance(bundle, dict):
            raise ValueError(f"profiles.{name} must be a mapping of request fields, got {bundle!r}: "
                             "fix it in config.yaml")
        unknown = sorted(set(bundle) - PROFILE_KEYS)
        if unknown:
            raise ValueError(
                f"{', '.join(f'profiles.{name}.{key}' for key in unknown)}: not a field a profile can "
                f"set. A profile takes these request fields: {', '.join(sorted(PROFILE_KEYS))} "
                "(preset, source_file and pages stay per call)")
        if bundle.get("hyde"):
            raise ValueError(f"profiles.{name}.hyde is {bundle['hyde']!r}: a profile cannot turn HyDE on "
                             "(it ships off, and only a call turns it on with hyde: true); set "
                             "hyde: false or remove it")
        if isinstance(bundle.get("audit_mode"), bool):
            raise ValueError(f"profiles.{name}.audit_mode is the boolean {bundle['audit_mode']}: YAML "
                             "reads an unquoted off / on as a boolean, so quote the mode, e.g. "
                             'audit_mode: "off"')
        profiles[name] = dict(bundle)
    return profiles


def fill(profile: dict, fields_set: set[str], model_fields: set[str]) -> dict:
    """The profile's entries a call takes: those whose key the caller did not set and
    the target model has."""
    return {key: value for key, value in profile.items()
            if key not in fields_set and key in model_fields}
