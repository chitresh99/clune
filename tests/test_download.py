import gzip
import io
import json
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from clune.ingest.download import (
    DownloadError,
    RateLimitedClient,
    UnsafeArchiveError,
    detect_source,
    download_all,
    extract_tar,
    find_main_tex,
    read_log,
)
from clune.ingest.manifest import ResolvedPaper

MAIN = b"\\documentclass{article}\n\\begin{document}\nHello $x$\n\\input{sec}\n\\end{document}\n"
PDF = b"%PDF-1.5\n fake pdf body"


def make_tar(files: dict[str, bytes], links: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tf.addfile(info)
    return buf.getvalue()


def paper(pid: str = "2305.18290", version: str = "v3") -> ResolvedPaper:
    t = datetime(2023, 5, 29, tzinfo=UTC)
    return ResolvedPaper(
        arxiv_id=pid, version=version, title="T", short_name="S", authors=[], primary_category="cs.LG",
        published=t, updated=t, reason="seed", title_score=100, title_check="match",
    )


# ------------------------------------------------------------------ detection


def test_detect_formats():
    tar = make_tar({"main.tex": MAIN})
    assert detect_source(gzip.compress(tar))[0] == "tar.gz"
    assert detect_source(tar)[0] == "tar"
    fmt, payload = detect_source(gzip.compress(MAIN))
    assert fmt == "tex.gz" and payload == MAIN
    assert detect_source(PDF)[0] == "pdf"
    assert detect_source(b"\x00\x01garbage")[0] == "unknown"


def test_detect_corrupt_gzip():
    with pytest.raises(DownloadError):
        detect_source(b"\x1f\x8b" + b"not really gzip")


# ----------------------------------------------------------------- extraction


def test_extract_tar_ok(tmp_path):
    n, warnings = extract_tar(make_tar({"main.tex": MAIN, "./sections/sec.tex": b"x"}), tmp_path / "out")
    assert n == 2 and warnings == []
    assert (tmp_path / "out" / "sections" / "sec.tex").read_bytes() == b"x"


@pytest.mark.parametrize("name", ["../evil.tex", "/etc/evil", "a/../../evil"])
def test_extract_rejects_traversal(tmp_path, name):
    with pytest.raises(UnsafeArchiveError):
        extract_tar(make_tar({"main.tex": MAIN, name: b"pwn"}), tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "evil.tex").exists()


def test_extract_skips_symlinks(tmp_path):
    n, warnings = extract_tar(make_tar({"main.tex": MAIN}, links={"link.tex": "/etc/passwd"}), tmp_path / "out")
    assert n == 1 and len(warnings) == 1
    assert not (tmp_path / "out" / "link.tex").exists()


# ----------------------------------------------------------------- main tex


def test_main_tex_single(tmp_path):
    (tmp_path / "paper.tex").write_bytes(MAIN)
    (tmp_path / "sec.tex").write_bytes(b"\\section{Intro}")
    assert find_main_tex(tmp_path)[0] == "paper.tex"


def test_main_tex_ignores_commented_documentclass(tmp_path):
    (tmp_path / "a.tex").write_bytes(b"% \\documentclass{article}\n% \\begin{document}\n")
    (tmp_path / "b.tex").write_bytes(MAIN)
    assert find_main_tex(tmp_path)[0] == "b.tex"


def test_main_tex_prefers_name_hint_then_size(tmp_path):
    (tmp_path / "supplement.tex").write_bytes(MAIN * 10)
    (tmp_path / "main.tex").write_bytes(MAIN)
    main, reason, cands = find_main_tex(tmp_path)
    assert main == "main.tex" and len(cands) == 2 and "name hint" in reason


def test_main_tex_readme_json(tmp_path):
    (tmp_path / "main.tex").write_bytes(MAIN)
    (tmp_path / "other.tex").write_bytes(MAIN)
    (tmp_path / "00README.json").write_text(
        json.dumps({"sources": [{"filename": "other.tex", "usage": "toplevel"}]})
    )
    assert find_main_tex(tmp_path)[:2] == ("other.tex", "00README toplevel")


def test_main_tex_none(tmp_path):
    (tmp_path / "sec.tex").write_bytes(b"\\section{x}")
    assert find_main_tex(tmp_path)[0] is None


# ------------------------------------------------------------------ driver


class FakeArxiv:
    def __init__(self, eprints: dict[str, bytes], fail_first: int = 0):
        self.eprints = eprints
        self.calls: list[str] = []
        self.fail_first = fail_first

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request.url.path)
        if self.fail_first > 0:
            self.fail_first -= 1
            return httpx.Response(503)
        kind, ident = request.url.path.strip("/").split("/", 1)
        if kind == "pdf":
            return httpx.Response(200, content=PDF)
        return httpx.Response(200, content=self.eprints[ident])


def client_for(fake: FakeArxiv) -> RateLimitedClient:
    return RateLimitedClient(httpx.Client(transport=httpx.MockTransport(fake.handler)), sleep=lambda s: None)


def test_download_ok_then_cached(tmp_path):
    fake = FakeArxiv({"2305.18290v3": gzip.compress(make_tar({"main.tex": MAIN, "sec.tex": b"s"}))})
    [rec] = download_all([paper()], tmp_path, http=client_for(fake))
    assert rec.status == "ok", rec.error
    assert rec.source and rec.source.format == "tar.gz" and rec.source.main_tex == "main.tex"
    assert (tmp_path / "raw/pdf/2305.18290.pdf").read_bytes() == PDF
    assert (tmp_path / "raw/src/2305.18290/sec.tex").exists()
    assert len(fake.calls) == 2

    seen: list[bool] = []
    download_all([paper()], tmp_path, http=client_for(fake), on_record=lambda r, c: seen.append(c))
    assert seen == [True] and len(fake.calls) == 2  # no new requests

    download_all([paper()], tmp_path, http=client_for(fake), force=True)
    assert len(fake.calls) == 4
    assert len(read_log(tmp_path / "raw/download_log.jsonl")) == 2


def test_download_refetches_when_file_tampered(tmp_path):
    fake = FakeArxiv({"2305.18290v3": gzip.compress(MAIN)})
    download_all([paper()], tmp_path, http=client_for(fake))
    (tmp_path / "raw/pdf/2305.18290.pdf").write_bytes(b"%PDF truncated")
    download_all([paper()], tmp_path, http=client_for(fake))
    assert len(fake.calls) == 4


def test_download_new_version_invalidates_cache(tmp_path):
    fake = FakeArxiv({"2305.18290v3": gzip.compress(MAIN), "2305.18290v4": gzip.compress(MAIN)})
    download_all([paper()], tmp_path, http=client_for(fake))
    [rec] = download_all([paper(version="v4")], tmp_path, http=client_for(fake))
    assert rec.version == "v4" and len(fake.calls) == 4


def test_download_pdf_only_logs_no_source(tmp_path):
    fake = FakeArxiv({"2305.18290v3": PDF})
    [rec] = download_all([paper()], tmp_path, http=client_for(fake))
    assert rec.status == "no_source"
    assert not (tmp_path / "raw/src/2305.18290").exists()
    # no_source is final: not refetched
    download_all([paper()], tmp_path, http=client_for(fake))
    assert len(fake.calls) == 2


def test_download_single_gzipped_tex(tmp_path):
    fake = FakeArxiv({"2305.18290v3": gzip.compress(MAIN)})
    [rec] = download_all([paper()], tmp_path, http=client_for(fake))
    assert rec.status == "ok" and rec.source and rec.source.format == "tex.gz"
    assert (tmp_path / "raw/src/2305.18290/main.tex").read_bytes() == MAIN


def test_download_retries_transient_errors(tmp_path):
    fake = FakeArxiv({"2305.18290v3": gzip.compress(MAIN)}, fail_first=2)
    [rec] = download_all([paper()], tmp_path, http=client_for(fake))
    assert rec.status == "ok"


def test_download_unsafe_archive_is_failed_not_raised(tmp_path):
    fake = FakeArxiv({"2305.18290v3": gzip.compress(make_tar({"main.tex": MAIN, "../x": b"x"}))})
    [rec] = download_all([paper()], tmp_path, http=client_for(fake))
    assert rec.status == "failed" and "traversal" in (rec.error or "")
    assert not (tmp_path / "raw/src/x").exists()


def test_rate_limiter_spaces_requests():
    t = [0.0]
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        t[0] += s

    c = RateLimitedClient(
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))),
        min_interval=3.0, sleep=sleep, clock=lambda: t[0],
    )
    c.get("https://x/a")
    t[0] += 1.0
    c.get("https://x/b")
    assert sleeps == [pytest.approx(2.0)]


def test_log_lines_are_valid_json(tmp_path):
    fake = FakeArxiv({"2305.18290v3": gzip.compress(MAIN)})
    download_all([paper()], tmp_path, http=client_for(fake))
    for line in Path(tmp_path / "raw/download_log.jsonl").read_text().splitlines():
        json.loads(line)
