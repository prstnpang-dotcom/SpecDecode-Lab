from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "pilot-v36-analysis-01" / "summary.json"
OUT = ROOT / "results" / "full-paper-assets"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual: float, expected: float, tolerance: float = 5e-7) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(f"expected {expected}, got {actual}")


def main() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    methods = summary["methods"]
    close(methods["FIXED_K4"]["ratio_mean_source_latencies_AR_over_method"], 1.011330920765296)
    close(methods["HF_DYNAMIC"]["ratio_mean_source_latencies_AR_over_method"], 0.9899428051298214)
    close(methods["GLOBAL"]["ratio_mean_source_latencies_AR_over_method"], 1.0010408757622817)
    close(methods["BUCKET"]["ratio_mean_source_latencies_AR_over_method"], 0.9967614633278473)
    assert methods["GLOBAL"]["selected_counts"]["AR"] == 16
    assert methods["BUCKET"]["selected_counts"]["AR"] == 16
    assert methods["GLOBAL"]["uncertain_request_count"] == 16
    assert methods["BUCKET"]["uncertain_request_count"] == 16
    close(summary["calibration_policy"]["cost"]["acquisition_seconds"], 17.174483499955386)
    close(summary["calibration_policy"]["cost"]["inclusive_seconds_before_serialization"], 19.808531099930406)

    paper = ROOT / "docs" / "manuscript" / "specdecode-full-paper-en.md"
    consultant = ROOT / "docs" / "application" / "consultant-research-report-zh-20261130.md"
    pdf = ROOT / "output" / "pdf" / "specdecode-full-paper-en.pdf"
    tex = ROOT / "docs" / "manuscript" / "specdecode-full-paper-en.tex"
    qa = ROOT / "evidence" / "verification" / "full-paper-pdf-qa" / "qa.json"
    citation_review = ROOT / "docs" / "reviews" / "acceptance" / "full-paper-citation-verification-20261130.md"
    math_review = ROOT / "docs/reviews/acceptance/math-citation-review-20261206.md"
    recomputed = ROOT / "results/paper-math-20261206/recomputed-metrics.json"
    math_audit = ROOT / "results/paper-math-20261206/audit.md"
    audit_script = ROOT / "scripts/recompute_paper_math_20261206.py"
    revision_log = ROOT / "docs/manuscript/math-revision-log-20261206.md"
    archive = ROOT / "docs/history/paper-pre-math-20261206"
    assets = sorted(OUT.glob("figure-[1-4]-*.pdf")) + sorted(OUT.glob("figure-[1-4]-*.png"))
    required = [paper, consultant, pdf, tex, qa, citation_review, math_review,
                recomputed, math_audit, audit_script, revision_log, SUMMARY,
                ROOT / "scripts/build_math_revision_pdf.py",
                ROOT / "scripts/inspect_full_paper_pdf.py",
                ROOT / "docs/manuscript/full-paper-evidence-map.md",
                ROOT / "docs/manuscript/full-paper-blueprint.md",
                ROOT / "STATUS.md", ROOT / "README.md", *assets]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise AssertionError(f"missing artifacts: {missing}")

    pdf_reader = PdfReader(pdf)
    qa_data = json.loads(qa.read_text(encoding="utf-8"))
    assert len(pdf_reader.pages) == qa_data["page_count"]
    assert qa_data["sha256"] == sha256(pdf), "PDF changed after rendering"
    assert qa_data["visual_review"] == "passed", "Latest render requires image inspection"
    assert len(qa_data["pages"]) == len(pdf_reader.pages)
    assert all(p["replacement_characters"] == 0 for p in qa_data["pages"])
    extracted = "\n".join((page.extract_text() or "") for page in pdf_reader.pages)
    assert "When Speculation Does Not Pay" in extracted
    assert "References" in extracted
    assert "\ufffd" not in extracted
    assert all(f"Figure {i}:" in extracted for i in range(1, 5))
    assert all(f"Table {i}:" in extracted for i in range(1, 4))

    # Bind independent arithmetic to the actual unchanged raw inputs and script.
    audit_data = json.loads(recomputed.read_text(encoding="utf-8"))
    assert audit_data["status"] == "passed"
    assert sha256(audit_script) == audit_data["audit_script_sha256"]
    for relative, expected in audit_data["input_sha256"].items():
        assert sha256(ROOT / relative) == expected, f"Evidence drift: {relative}"
    # Reviews must cover these manuscript bytes, not an earlier approved version.
    for review in (math_review, math_audit):
        review_text = review.read_text(encoding="utf-8").lower()
        for document in (paper, consultant):
            assert sha256(document) in review_text, f"Stale review: {review}"

    # Preserve the original experimental summaries and all four figure assets.
    old_manifest = json.loads((archive / "full-paper-artifact-manifest.json").read_text(encoding="utf-8"))
    old_hashes = {item["path"]: item["sha256"] for item in old_manifest["artifacts"]}
    for unchanged in [SUMMARY, *assets]:
        relative = str(unchanged.relative_to(ROOT))
        assert sha256(unchanged) == old_hashes[relative], f"Retained result changed: {relative}"
    archive_names = ["specdecode-full-paper-en.md", "specdecode-full-paper-en.tex",
                     "specdecode-full-paper-en.pdf", "consultant-research-report-zh-20261130.md"]
    for original, name in zip([paper, tex, pdf, consultant], archive_names):
        assert sha256(archive / name) == old_hashes[str(original.relative_to(ROOT))]

    md_text = paper.read_text(encoding="utf-8")
    tex_text = tex.read_text(encoding="utf-8")
    for content in (md_text, tex_text):
        assert re.findall(r"\\tag\{(\d+)\}", content) == [str(i) for i in range(1, 13)]
    assert re.findall(r"^\[(\d+)\]", md_text, re.M) == [str(i) for i in range(1, 16)]
    assert tex_text.count(r"\begin{table}") == 3
    latex_log = (ROOT / "output/pdf/specdecode-full-paper-en.log").read_text(encoding="utf-8")
    assert not re.search(r"Overfull|Missing character|Undefined control sequence|^!", latex_log, re.M)

    forbidden_claims = ["novel algorithm", "universal speedup", "1000 token/s"]
    paper_text = paper.read_text(encoding="utf-8").lower()
    for phrase in forbidden_claims:
        if phrase in paper_text:
            raise AssertionError(f"forbidden unqualified phrase in paper: {phrase}")

    manifest = {
        "revision_date": "2026-12-06",
        "scope": "mathematical/statistical writing revision, retained-log CPU audit and PDF QA; exploratory pilot, no new model runs or inferential statistics",
        "verified_facts": {
            "fixed_k4_ratio_of_means": 1.011330920765296,
            "hf_dynamic_ratio_of_means": 0.9899428051298214,
            "global_selected_ar_rows": 16,
            "bucket_selected_ar_rows": 16,
            "calibration_acquisition_seconds": 17.174483499955386,
            "calibration_inclusive_seconds": 19.808531099930406,
            "pdf_pages": len(pdf_reader.pages),
            "numbered_equations": 12,
            "references": 15,
            "unchanged_input_hashes_checked": len(audit_data["input_sha256"]),
            "frozen_engine_code_hash": audit_data["tested_code_hash"],
        },
        "old_version_archive": str(archive.relative_to(ROOT)),
        "unexecuted": audit_data["unexecuted"],
        "not_computed": audit_data["not_computed"],
        "artifacts": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in required
        ],
        "verifier": str(Path(__file__).relative_to(ROOT)),
        "verifier_sha256": sha256(Path(__file__)),
        "status": "passed",
    }
    manifest_path = OUT / "full-paper-artifact-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "manifest": str(manifest_path), "artifacts": len(required)}))


if __name__ == "__main__":
    main()
