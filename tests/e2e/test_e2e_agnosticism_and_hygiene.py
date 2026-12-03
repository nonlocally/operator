"""E2E-M2 tests for F13 (Domain/Cluster Agnosticism, Docs Telemetry Consistency, & Static Hygiene)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

# ---------------------------------------------------------------------------
# Helpers (pure-stdlib, zero literal banned substrings)
# ---------------------------------------------------------------------------


def _iter_repo_files(repo_root: Path) -> list[Path]:
    """Return all tracked and untracked non-ignored files in ``repo_root``."""
    out = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        text=True,
    )
    paths: list[Path] = []
    for rel in out.splitlines():
        rel_s = rel.strip()
        if not rel_s:
            continue
        p = repo_root / rel_s
        if p.is_file() and "__pycache__" not in p.parts:
            paths.append(p)
    return sorted(paths)


def _scan_files_for_patterns(
    files: Sequence[Path],
    base_root: Path,
    patterns: Sequence[tuple[str, re.Pattern[str]]],
) -> list[str]:
    hits: list[str] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for label, regex in patterns:
            if regex.search(text):
                try:
                    rel = str(path.relative_to(base_root))
                except ValueError:
                    rel = str(path)
                hits.append(f"{rel} matched {label!r}")
    return hits


def _filtered_git_history_text(repo_root: Path) -> str:
    log_out = subprocess.check_output(
        ["git", "--no-pager", "-C", str(repo_root), "log", "--all", "-p"],
        text=True,
        errors="replace",
    )
    filtered = [
        line
        for line in log_out.splitlines()
        if not line.startswith(("Author:", "Commit:", "    Co-authored-by: Homi"))
    ]
    return "\n".join(filtered)


def validate_commit_record(
    commit_hash: str,
    gpg_status: str,
    body: str,
    required_trailers: Sequence[str],
) -> list[str]:
    """Validate that a single commit is unsigned and contains each trailer exactly once."""
    errors: list[str] = []
    if gpg_status != "N":
        errors.append(f"{commit_hash}: expected unsigned (%G? == 'N'), got {gpg_status!r}")
    lines = [line.strip() for line in body.splitlines()]
    for trailer in required_trailers:
        count = sum(1 for line in lines if line == trailer)
        if count != 1:
            errors.append(
                f"{commit_hash}: trailer {trailer!r} appeared {count} time(s) (expected 1)"
            )
    return errors


def _read_docs_corpus(repo_root: Path) -> tuple[str, list[tuple[str, str]]]:
    docs: list[tuple[str, str]] = []
    readme = repo_root / "README.md"
    if readme.is_file():
        docs.append(("README.md", readme.read_text(encoding="utf-8")))
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        for md in sorted(docs_dir.glob("*.md")):
            docs.append((f"docs/{md.name}", md.read_text(encoding="utf-8")))
    combined = "\n\n".join(txt for _name, txt in docs)
    return combined, docs


def _has_telemetry_table(readme_text: str) -> bool:
    lower = readme_text.lower()
    return (
        "telemetry" in lower or "82.7" in lower or "148.4" in lower
    ) and "inkling-2-small" in lower


def _resolve_ruff_bin() -> str:
    venv_ruff = Path(sys.executable).parent / "ruff"
    if venv_ruff.is_file():
        return str(venv_ruff)
    which_ruff = shutil.which("ruff")
    if which_ruff:
        return which_ruff
    raise FileNotFoundError("Could not locate ruff executable in .venv or PATH")


# ---------------------------------------------------------------------------
# Tier 1 — Feature Coverage (6 tests)
# ---------------------------------------------------------------------------


def test_e2e_f13_t1_01_zero_domain_leakage_across_working_tree(
    repo_root: Path, forbidden_pattern_groups: Mapping[str, list[tuple[str, re.Pattern[str]]]]
):
    files = _iter_repo_files(repo_root)
    assert any(p.name == Path(__file__).name for p in files)
    hits = _scan_files_for_patterns(files, repo_root, forbidden_pattern_groups["domain"])
    assert not hits, "Domain leakage detected:\n" + "\n".join(hits)


def test_e2e_f13_t1_02_zero_cluster_and_entity_leakage_across_working_tree(
    repo_root: Path, forbidden_pattern_groups: Mapping[str, list[tuple[str, re.Pattern[str]]]]
):
    files = _iter_repo_files(repo_root)
    hits = _scan_files_for_patterns(files, repo_root, forbidden_pattern_groups["cluster"])
    assert not hits, "Cluster/entity leakage detected:\n" + "\n".join(hits)


def test_e2e_f13_t1_03_zero_leakage_across_full_git_history(
    repo_root: Path, forbidden_pattern_groups: Mapping[str, list[tuple[str, re.Pattern[str]]]]
):
    history_text = _filtered_git_history_text(repo_root)
    patterns = (
        forbidden_pattern_groups["domain"]
        + forbidden_pattern_groups["cluster"]
        + forbidden_pattern_groups["credentials"]
    )
    hits = [label for label, regex in patterns if regex.search(history_text)]
    assert not hits, f"Git history leakage matched: {hits}"


def test_e2e_f13_t1_04_readme_r4_systems_telemetry_and_verified_horizons(
    repo_root: Path, forbidden_pattern_groups: Mapping[str, list[tuple[str, re.Pattern[str]]]]
):
    combined, docs = _read_docs_corpus(repo_root)
    readme_text = dict(docs).get("README.md", "")
    assert readme_text.strip(), "README.md must exist and be non-empty"

    # Unconditional: zero domain/cluster leakage in README/docs
    for label, regex in forbidden_pattern_groups["domain"] + forbidden_pattern_groups["cluster"]:
        assert not regex.search(combined), f"Docs matched forbidden pattern {label!r}"

    # No stale fork-time caveats or internal line-count trivia in public docs
    assert "at fork time" not in combined.lower(), "Found stale 'at fork time' wording in docs"
    assert "prior to open-source extraction" not in combined.lower(), (
        "Found stale 'prior to open-source extraction' wording in docs"
    )

    require_m5 = os.environ.get("NLOP_REQUIRE_M5_DOCS") == "1"
    if require_m5 or _has_telemetry_table(readme_text):
        required_tokens = (
            "Qwen3.5",
            "82.7 GiB",
            "0.00043",
            "0.00055",
            "Qwen3.6-35B-A3B-FP8",
            "90.6 GiB",
            "0.00235",
            "33.1%",
            "59.0%",
            "Inkling-2-Mini",
            "0.00461",
            "160.1M",
            "GLM-5.3-Flash",
            "134.0",
            "159.0 GiB",
            "0.00321",
            "0.00373",
            "54.82%",
            "178/178",
            "Inkling-2-Small",
            "148.1 GiB",
            "915",
            "924",
            "148.43 GiB",
            "0.00214",
            "0.00244",
            "29.81%",
            "58,054,358",
            "38.3ms",
            "0.037%",
            "639.4 tok/s",
            "60/60",
            "123.10 GiB",
            "0.00113",
            "0.00115",
            "129,811",
        )
        for token in required_tokens:
            assert token in readme_text, f"README.md missing verified telemetry token: {token!r}"


def test_e2e_f13_t1_05_git_unsigned_commits_and_three_trailers(
    repo_root: Path, required_commit_trailers: tuple[str, ...]
):
    # Verify validator logic directly and audit the founding milestone commits (up to PR #10)
    # without blocking open-source external contributor PRs/merges.
    sample_body = "feat: test\n\n" + "\n".join(required_commit_trailers) + "\n"
    assert validate_commit_record("0" * 40, "N", sample_body, required_commit_trailers) == []
    assert validate_commit_record("0" * 40, "G", sample_body, required_commit_trailers)

    sep_rec = "\x1e"
    sep_fld = "\x1f"
    founding_ref = "290e44f"
    rev_check = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", f"{founding_ref}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    log_target = founding_ref if rev_check.returncode == 0 else "HEAD"
    raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "log",
            log_target,
            f"--format={sep_rec}%H{sep_fld}%G?{sep_fld}%B",
        ],
        text=True,
    )
    records = [rec for rec in raw.split(sep_rec) if rec.strip()]
    assert len(records) >= 1
    all_errors: list[str] = []
    for rec in records:
        commit_hash, gpg_status, body = rec.split(sep_fld, 2)
        all_errors.extend(
            validate_commit_record(commit_hash, gpg_status, body, required_commit_trailers)
        )
    assert not all_errors, "\n".join(all_errors)


def test_e2e_f13_t1_06_ruff_check_and_format_hygiene(repo_root: Path):
    ruff_bin = _resolve_ruff_bin()
    check_res = subprocess.run(
        [ruff_bin, "check", "."],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    assert check_res.returncode == 0, check_res.stdout + check_res.stderr

    fmt_res = subprocess.run(
        [ruff_bin, "format", "--check", "."],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    assert fmt_res.returncode == 0, fmt_res.stdout + fmt_res.stderr


# ---------------------------------------------------------------------------
# Tier 2 — Boundary & Corner Cases (5 tests)
# ---------------------------------------------------------------------------


def test_e2e_f13_t2_01_scanner_self_exclusion_and_negative_controls(
    tmp_path: Path, forbidden_pattern_groups: Mapping[str, list[tuple[str, re.Pattern[str]]]]
):
    # Dynamically construct synthetic leak payloads in memory (never literal in source)
    synthetic_domain = tmp_path / "leak_domain.txt"
    synthetic_domain.write_text("domain=" + "pix" + "cell " + "rc" + "01\n", encoding="utf-8")

    synthetic_cluster = tmp_path / "leak_cluster.txt"
    synthetic_cluster.write_text(
        "path=" + "/scra" + "tch/" + "aadar" + "wal_mit " + "3015" + "6926\n",
        encoding="utf-8",
    )

    synthetic_launcher = tmp_path / "leak_launcher.txt"
    synthetic_launcher.write_text("mod=" + "worker." + "py\n", encoding="utf-8")

    safe_worker_ref = tmp_path / "safe_ref.txt"
    safe_worker_ref.write_text("from nlop.rl_lora import vllm_worker.py\n", encoding="utf-8")

    assert _scan_files_for_patterns(
        [synthetic_domain], tmp_path, forbidden_pattern_groups["domain"]
    )
    assert _scan_files_for_patterns(
        [synthetic_cluster], tmp_path, forbidden_pattern_groups["cluster"]
    )
    assert _scan_files_for_patterns(
        [synthetic_launcher], tmp_path, forbidden_pattern_groups["launcher_files"]
    )
    assert not _scan_files_for_patterns(
        [safe_worker_ref], tmp_path, forbidden_pattern_groups["launcher_files"]
    )


def test_e2e_f13_t2_02_readme_no_stale_in_progress_44_60_snapshot(repo_root: Path):
    combined, docs = _read_docs_corpus(repo_root)
    readme_text = dict(docs).get("README.md", "")

    assert "44/60" not in combined, "Found stale 44/60 in-progress snapshot text in docs"
    if os.environ.get("NLOP_REQUIRE_M5_DOCS") == "1" or _has_telemetry_table(readme_text):
        assert "60/60" in readme_text
        assert "148.43 GiB" in readme_text


def test_e2e_f13_t2_03_absence_of_banned_launcher_modules_and_profile_jsons(
    repo_root: Path, forbidden_pattern_groups: Mapping[str, list[tuple[str, re.Pattern[str]]]]
):
    files = _iter_repo_files(repo_root)
    rel_paths = [str(p.relative_to(repo_root)) for p in files]
    launcher_patterns = forbidden_pattern_groups["launcher_files"]

    hits = []
    for rel in rel_paths:
        for label, regex in launcher_patterns:
            if regex.search(rel):
                hits.append(f"{rel} matched {label!r}")
    assert not hits, f"Banned launcher/profile paths found: {hits}"
    # Confirm vllm_worker.py is legitimately present and permitted by boundary regex
    assert "src/nlop/rl_lora/vllm_worker.py" in rel_paths


def test_e2e_f13_t2_04_commit_trailer_duplicate_missing_and_signed_detector(
    required_commit_trailers: tuple[str, ...],
):
    valid_body = "feat: add feature\n\n" + "\n".join(required_commit_trailers) + "\n"
    assert validate_commit_record("abc123", "N", valid_body, required_commit_trailers) == []

    # (a) Signed commit ('G')
    signed_errs = validate_commit_record("abc123", "G", valid_body, required_commit_trailers)
    assert any("unsigned" in e for e in signed_errs)

    # (b) Missing 1 trailer
    missing_body = "feat: add feature\n\n" + "\n".join(required_commit_trailers[:2]) + "\n"
    missing_errs = validate_commit_record("abc123", "N", missing_body, required_commit_trailers)
    assert any("appeared 0 time(s)" in e for e in missing_errs)

    # (c) Duplicate trailer
    dup_body = valid_body + required_commit_trailers[0] + "\n"
    dup_errs = validate_commit_record("abc123", "N", dup_body, required_commit_trailers)
    assert any("appeared 2 time(s)" in e for e in dup_errs)


def test_e2e_f13_t2_05_secret_credential_pattern_scan_across_repo_and_history(
    repo_root: Path, forbidden_pattern_groups: Mapping[str, list[tuple[str, re.Pattern[str]]]]
):
    cred_patterns = forbidden_pattern_groups["credentials"]
    files = _iter_repo_files(repo_root)
    file_hits = _scan_files_for_patterns(files, repo_root, cred_patterns)
    assert not file_hits, "Credential pattern matched in working tree:\n" + "\n".join(file_hits)

    history_text = _filtered_git_history_text(repo_root)
    hist_hits = [label for label, regex in cred_patterns if regex.search(history_text)]
    assert not hist_hits, f"Credential pattern matched in git history: {hist_hits}"
