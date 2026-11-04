from datetime import UTC, datetime
from pathlib import Path

import pytest

from clune.ingest.manifest import (
    ArxivMetadata,
    ManifestError,
    ManifestRow,
    load_resolved,
    read_manifest,
    resolve,
    title_score,
    write_resolved,
)

T = datetime(2023, 5, 29, tzinfo=UTC)


def meta(pid: str, title: str, version: str = "v3") -> ArxivMetadata:
    return ArxivMetadata(
        arxiv_id=pid, version=version, title=title, authors=["A. Author"],
        primary_category="cs.LG", published=T, updated=T,
    )


CANON = {
    "2305.18290": "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
    "1707.06347": "Proximal Policy Optimization Algorithms",
    "2402.01306": "KTO: Model Alignment as Prospect Theoretic Optimization",
    "2203.02155": "Training language models to follow instructions with human feedback",
}


def fake_fetch(ids):
    return [meta(i, CANON[i]) for i in ids if i in CANON]


def write_csv(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "manifest.csv"
    p.write_text("arxiv_id,title,reason\n" + body, encoding="utf-8")
    return p


@pytest.mark.parametrize(
    ("short", "pid"),
    [("DPO", "2305.18290"), ("PPO", "1707.06347"), ("KTO", "2402.01306")],
)
def test_title_score_accepts_acronyms(short, pid):
    assert title_score(short, CANON[pid]) >= 70


def test_title_score_rejects_unrelated():
    assert title_score("DPO", CANON["1707.06347"]) < 70


def test_read_manifest_rejects_bad_and_duplicate_ids(tmp_path):
    with pytest.raises(ManifestError, match="malformed"):
        read_manifest(write_csv(tmp_path, "2305.18290v3,DPO,seed\n"))
    with pytest.raises(ManifestError, match="duplicate"):
        read_manifest(write_csv(tmp_path, "2305.18290,DPO,seed\n2305.18290,DPO,seed\n"))


def test_resolve_pins_version_and_flags_mismatch():
    rows = [
        ManifestRow(arxiv_id="2305.18290", title="DPO", reason="seed"),
        ManifestRow(arxiv_id="2203.02155", title="InstructGPT", reason="seed"),
    ]
    resolved, problems = resolve(rows, fetch=fake_fetch)
    assert [p.arxiv_id for p in resolved.papers] == ["2305.18290"]
    assert resolved.papers[0].version == "v3"
    assert len(problems) == 1 and "2203.02155" in problems[0]

    resolved, problems = resolve(rows, fetch=fake_fetch, accept=["2203.02155"])
    assert problems == []
    assert resolved.by_id()["2203.02155"].title_check == "accepted"


def test_resolve_reports_missing_id():
    rows = [ManifestRow(arxiv_id="9999.99999", title="Nope", reason="x")]
    resolved, problems = resolve(rows, fetch=fake_fetch)
    assert resolved.papers == [] and "not found" in problems[0]


def test_resolved_roundtrip(tmp_path):
    rows = [ManifestRow(arxiv_id="2305.18290", title="DPO", reason="seed")]
    resolved, _ = resolve(rows, fetch=fake_fetch)
    path = tmp_path / "manifest.resolved.json"
    write_resolved(resolved, path)
    assert load_resolved(path) == resolved


def test_seed_manifest_is_well_formed():
    rows = read_manifest(Path(__file__).resolve().parents[1] / "data" / "manifest.csv")
    assert len(rows) >= 12
