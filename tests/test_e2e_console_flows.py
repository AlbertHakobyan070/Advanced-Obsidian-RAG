"""End-to-end: the 0.37 console flows against a REAL console process and REAL jobs (opt-in).

Skipped unless NOETRIX_E2E=1. The embedding model must already be in the local Hugging Face cache
(run with rag.bat's HF_HOME / HF_HUB_CACHE values and HF_HUB_OFFLINE=1). Takes a few minutes: every
index job loads the embedder.

Isolation: the console's jobs run `python main.py ...` with cwd = the code's folder and load the
config.yaml there, so the test runs a throwaway COPY of the git-tracked files (never the data junction)
with a scratch config built from config.example.yaml, a scratch vault and a scratch store. Before any
job runs it asserts that every path in that config resolves inside the temp folder, and the console
gets no *_KEY / *TOKEN / *SECRET variables, so nothing can reach a live store or a paid API.

What it proves, end to end: upload a canvas -> Place -> ingest + append -> its chunks in Chroma and
BM25; a colliding canvas is refused with nothing moved and nothing queued; Vault -> Ingest plans and
queues new and indexed picks, a refresh replaces rows instead of duplicating them, and the store matches
the chunk files; a full rebuild refuses while the new vault_* lane file holds rows.
"""
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

if os.environ.get("NOETRIX_E2E") != "1":
    pytest.skip("end-to-end console test: set NOETRIX_E2E=1 to run it", allow_module_level=True)

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL = "BAAI/bge-small-en-v1.5"
TEXT = ("Gradient descent updates parameters by stepping against the gradient of the loss. The "
        "learning rate scales each step; too large a rate diverges and too small a rate crawls. ")
TERMINAL = {"done", "failed", "cancelled", "skipped"}


def _text_canvas(tag: str, n: int) -> str:
    nodes = [{"id": f"{tag}{i}", "type": "text", "x": i * 450, "y": 0, "width": 400, "height": 300,
              "text": f"## {tag} concept {i}\n\n" + TEXT * 3} for i in range(n)]
    return json.dumps({"nodes": nodes, "edges": []})


def _note(title: str) -> str:
    return f"# {title}\n\n## Idea\n\n{TEXT * 4}\n\n## Example\n\n{TEXT * 3}\n"


def _child_env() -> dict:
    env = {k: v for k, v in os.environ.items()
           if not re.search(r"(KEY|TOKEN|SECRET|PASSWORD)$", k, re.I)}
    env.pop("PYTHONPATH", None)
    env.update(PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1")
    return env


def _run(app: Path, *args: str) -> None:
    r = subprocess.run([sys.executable, "main.py", *args], cwd=app, env=_child_env(),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    assert r.returncode == 0, f"main.py {' '.join(args)} -> {r.returncode}\n{(r.stdout + r.stderr)[-3000:]}"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=60)


def _scratch_config(tmp: Path, dead_port: int) -> dict:
    cfg = yaml.safe_load((ROOT / "config.example.yaml").read_text(encoding="utf-8"))
    for lane in ("pdf", "code", "notebooks", "canvas"):          # one root: the scratch vault
        cfg.setdefault(lane, {}).pop("vault_path", None)
    cfg["parser"]["vault_path"] = (tmp / "vault").as_posix()
    cfg["paths"].update(chroma_dir=(tmp / "store/chroma_db").as_posix(),
                        bm25_index=(tmp / "store/bm25_index.pkl").as_posix())
    cfg["embedding"].update(provider="local", local_model=MODEL)
    cfg.setdefault("graph", {})["embedding_provider"] = None
    web = cfg["webui"]
    web.update(rag_api=f"http://127.0.0.1:{dead_port}", inbox_dir="Inbox", vault_tree_root="",
               auto_restart_rag=False)
    web.setdefault("release_check", {})["bundle_app_dir"] = None
    cfg.setdefault("knowledge_map", {})["staging_dir"] = (tmp / "km_staging").as_posix()
    return cfg


def _assert_inside(app: Path, tmp: Path) -> None:
    """Every path-like config value must resolve inside the temp folder, BEFORE any job runs."""
    from src.utils.config_loader import Config, expand_env
    data = yaml.safe_load((app / "config.yaml").read_text(encoding="utf-8"))
    cfg, outside, checked = Config(expand_env(data), app), [], 0

    def walk(d, pre=""):
        nonlocal checked
        for k, v in d.items():
            key = f"{pre}{k}"
            if isinstance(v, dict):
                walk(v, key + ".")
            elif (isinstance(v, str) and v and "://" not in v and ("/" in v or "\\" in v)
                  and k.endswith(("_dir", "_file", "_index", "_path", "path"))):
                checked += 1
                p = cfg.path(key).resolve()
                if tmp not in p.parents:
                    outside.append(f"{key} -> {p}")
    walk(data)
    assert checked >= 5 and not outside, (checked, outside)


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        pytest.skip("huggingface_hub is not installed")
    if not isinstance(try_to_load_from_cache(MODEL, "config.json"), str):
        pytest.skip(f"{MODEL} is not in the local Hugging Face cache (set HF_HOME / HF_HUB_CACHE)")
    if shutil.which("git") is None:
        pytest.skip("git is needed to copy the tracked files")

    tmp = tmp_path_factory.mktemp("e2e").resolve()
    app, vault = tmp / "app", tmp / "vault"
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True,
                             check=True).stdout.decode("utf-8").split("\0")
    for rel in filter(None, tracked):                # tracked files only: never the data junction
        src = ROOT / rel
        if src.is_file():
            (app / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, app / rel)
    (app / "data").mkdir(exist_ok=True)
    (app / ".env").write_text("", encoding="utf-8")  # load_config then never searches upward
    dead = _free_port()
    (app / "config.yaml").write_text(yaml.safe_dump(_scratch_config(tmp, dead), sort_keys=False,
                                                    allow_unicode=True), encoding="utf-8")
    _assert_inside(app, tmp)

    for d in ("Notes", "Boards", "Maps", "OldMaps", "Inbox"):
        (vault / d).mkdir(parents=True)
    (vault / "Notes/alpha.md").write_text(_note("Alpha"), encoding="utf-8")
    (vault / "Notes/beta.md").write_text(_note("Beta"), encoding="utf-8")
    (vault / "Boards/textboard.canvas").write_text(_text_canvas("board", 3), encoding="utf-8")
    (vault / "OldMaps/x.canvas").write_text(_text_canvas("oldx", 3), encoding="utf-8")
    (vault / "Boards/files.canvas").write_text(json.dumps({"nodes": [
        {"id": "f", "type": "file", "file": "Notes/alpha.md", "x": 0, "y": 0, "width": 400, "height": 400}],
        "edges": []}), encoding="utf-8")

    # Seed: alpha in the base corpus, the whole-vault canvas lane appended. beta stays new.
    _run(app, "ingest-md", "--include-path", "Notes/alpha.md", "--output", "data/seed_md_chunks.jsonl")
    (app / "data/seed_md_chunks.jsonl").rename(app / "data/chunks.jsonl")
    _run(app, "index")
    _run(app, "ingest-canvas")
    _run(app, "index", "--append", "data/canvas_chunks.jsonl")
    (vault / "Boards/fresh.canvas").write_text(_text_canvas("fresh", 2), encoding="utf-8")

    port, log = _free_port(), open(tmp / "console.log", "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "manage_api:app", "--host", "127.0.0.1",
                             "--port", str(port)], cwd=app, env=_child_env(), stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            if proc.poll() is not None:
                break
            try:
                if requests.get(f"{base}/api/canvas/staged", timeout=5).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise AssertionError("the console did not come up in 240 s")
        assert proc.poll() is None, (tmp / "console.log").read_text(encoding="utf-8")[-3000:]
        yield SimpleNamespace(base=base, app=app, vault=vault, tmp=tmp)
    finally:
        _kill_tree(proc)
        log.close()


def _wait(e2e, ids: list[str], timeout: float = 900) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        jobs = {j["id"]: j for j in requests.get(f"{e2e.base}/api/jobs", timeout=30).json()["jobs"]}
        if all(jobs[i]["status"] in TERMINAL for i in ids):
            return jobs
        time.sleep(2)
    raise AssertionError(f"jobs {ids} still running after {timeout} s")


def _upload(e2e, name: str, text: str) -> None:
    r = requests.post(f"{e2e.base}/api/upload", data={"subdir": "_canvas"},
                      files=[("files", (name, text.encode("utf-8"), "application/json"))], timeout=60)
    assert r.ok, r.text


def _store(e2e) -> dict:
    """Chunk ids per JSONL file, the dense store's ids per source file, and the BM25 count."""
    import chromadb
    from src.utils.config_loader import Config, expand_env
    data = yaml.safe_load((e2e.app / "config.yaml").read_text(encoding="utf-8"))
    cfg = Config(expand_env(data), e2e.app)
    files = {}
    for f in sorted((e2e.app / "data").glob("*chunks.jsonl")):
        recs = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        files[f.name] = [r.get("id") or r.get("doc_id") for r in recs]
    col = chromadb.PersistentClient(path=str(cfg.path("paths.chroma_dir"))).get_collection(
        cfg.get("paths.collection_name"))
    got = col.get(include=["metadatas"])
    by_src = {}
    for i, m in zip(got["ids"], got["metadatas"]):
        by_src.setdefault(str((m or {}).get("source_file", "?")).replace("\\", "/"), []).append(i)
    bm25 = json.loads(Path(str(cfg.path("paths.bm25_index")) + ".meta.json").read_text(encoding="utf-8"))
    return {"files": files, "dense": set(got["ids"]), "by_src": by_src, "bm25": bm25["count"]}


def _consistent(s: dict) -> None:
    rows = [i for ids in s["files"].values() for i in ids]
    assert len(rows) == len(set(rows)), "a chunk id appears in two JSONL rows"
    assert set(rows) == s["dense"], (set(rows) ^ s["dense"])
    assert s["bm25"] == len(rows)


def _status(e2e) -> dict:
    return requests.get(f"{e2e.base}/api/canvas/files?status=1", timeout=120).json()["status"]


def test_place_moves_a_dropped_canvas_and_indexes_it(e2e):
    _upload(e2e, "dropme.canvas", _text_canvas("drop", 3))
    assert (e2e.vault / "Inbox/_canvas/dropme.canvas").is_file()
    r = requests.post(f"{e2e.base}/api/canvas/place", timeout=300,
                      json={"source": "inbox", "name": "dropme.canvas", "dest_dir": "Maps"})
    assert r.status_code == 200, r.text
    ids = [j["id"] for j in r.json()["jobs"]]      # Place answers job records; the queue answers ids
    jobs = _wait(e2e, ids)
    assert [(jobs[i]["kind"], jobs[i]["status"], jobs[i]["returncode"]) for i in ids] == [
        ("ingest_canvas", "done", 0), ("index_append", "done", 0)]
    assert (e2e.vault / "Maps/dropme.canvas").is_file()
    assert not (e2e.vault / "Inbox/_canvas/dropme.canvas").exists()
    s = _store(e2e)
    _consistent(s)
    assert len(s["by_src"]["Maps/dropme.canvas"]) == 3
    assert _status(e2e)["Maps/dropme.canvas"]["chunks"] == 3


def test_place_refuses_a_colliding_canvas_and_moves_nothing(e2e):
    _upload(e2e, "x.canvas", _text_canvas("newx", 3))
    before = len(requests.get(f"{e2e.base}/api/jobs", timeout=30).json()["jobs"])
    r = requests.post(f"{e2e.base}/api/canvas/place", timeout=300,
                      json={"source": "inbox", "name": "x.canvas", "dest_dir": "Maps"})
    assert r.status_code == 400, r.text
    err = r.json()["error"]
    assert err.startswith("nothing was moved") and "OldMaps/x.canvas" in err
    assert (e2e.vault / "Inbox/_canvas/x.canvas").is_file()
    assert not (e2e.vault / "Maps/x.canvas").exists()
    assert len(requests.get(f"{e2e.base}/api/jobs", timeout=30).json()["jobs"]) == before


def test_vault_to_ingest_plans_queues_and_indexes(e2e):
    picks = ["Notes/beta.md", "Boards/fresh.canvas", "Boards/files.canvas",
             "Boards/textboard.canvas", "Notes/alpha.md"]
    p = requests.post(f"{e2e.base}/api/ingest/from_vault/plan", json={"paths": picks}, timeout=300).json()
    new = {path for g in p["new"] for path in g["paths"]}
    assert new == {"Notes/beta.md", "Boards/fresh.canvas"}
    assert {path for g in p["refresh"] for path in g["paths"]} == {"Boards/textboard.canvas"}
    assert "vault_markdown_" in json.dumps(p["new"])
    skipped = {s["path"]: s["reason"] for s in p["skipped"]}
    assert skipped["Boards/files.canvas"].startswith("has no text node")
    assert "versioning" in skipped["Notes/alpha.md"]

    r = requests.post(f"{e2e.base}/api/ingest/from_vault/queue", json={"paths": picks}, timeout=300)
    assert r.status_code == 200, r.text
    q = r.json()
    assert q["ok"] and set(q["queued_paths"]) == new | {"Boards/textboard.canvas"}
    jobs = _wait(e2e, q["jobs"])
    assert all((jobs[i]["status"], jobs[i]["returncode"]) == ("done", 0) for i in q["jobs"]), \
        [(jobs[i]["kind"], jobs[i]["status"], jobs[i]["returncode"]) for i in q["jobs"]]

    s = _store(e2e)
    _consistent(s)
    assert len(s["by_src"]["Boards/textboard.canvas"]) == 3       # refreshed, not duplicated
    assert len(s["by_src"]["Boards/fresh.canvas"]) == 2
    assert any(n.startswith("vault_markdown_") and s["files"][n] for n in s["files"])
    assert _status(e2e)["Boards/fresh.canvas"]["chunks"] == 2


def test_a_full_rebuild_refuses_while_the_vault_lane_holds_rows(e2e):
    r = requests.post(f"{e2e.base}/api/jobs", json={"kind": "index_rebuild", "params": {}}, timeout=60)
    assert r.status_code == 200, r.text
    jid = r.json()["job"]["id"]
    job = _wait(e2e, [jid])[jid]
    assert (job["status"], job["returncode"]) == ("failed", 2)
    out = Path(job["log_file"]).read_text(encoding="utf-8", errors="replace")
    assert "would drop out of both indexes" in out and "vault_markdown_" in out
