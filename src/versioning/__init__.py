"""Document versioning (docs/superpowers/specs/2026-12-11-document-versioning-design.md).

  state.py   the per-document record (state.json), its lock, the history files
  scan.py    walk the vault against the indexed sources and the records -> a snapshot
  update.py  adopt, plan, update, keep, and the recording hook of `index --append`

Every file lives in <active vault's data dir>/versions/. Off by default (versioning.enabled).
"""
