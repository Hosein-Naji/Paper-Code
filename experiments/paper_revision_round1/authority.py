"""Read-only reconstruction of retained authority; writes only revision outputs.

Never calls legacy builders, trainers or finalizers. DOCX files are opened as ZIP
archives for content extraction, with no saving or conversion of source documents.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/paper_revision_round1_20261002/authority"
HIST = ROOT / "outputs/final_methodology_run"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    if isinstance(obj, str):
        path.write_text(obj, encoding="utf-8")
    else:
        path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")


def verify_manifests():
    report = {"checked_utc": datetime.now(timezone.utc).isoformat(), "manifests": {}}
    for name in ("source_manifest.json", "artifact_manifest.json"):
        manifest = json.loads((HIST / name).read_text(encoding="utf-8"))
        rows = []
        for row in manifest["files"]:
            p = ROOT / row["path"]
            actual = digest(p) if p.is_file() else None
            rows.append({**row, "actual_sha256": actual, "matched": actual == row["sha256"]})
        report["manifests"][name] = {"manifest_sha256": digest(HIST / name), "count": len(rows), "bytes": sum(x.get("bytes", 0) for x in rows), "mismatches": [x["path"] for x in rows if not x["matched"]], "files": rows}
    seal = json.loads((HIST / "pre_run_seal.json").read_text(encoding="utf-8"))
    report["seal_digests"] = [{"path": name, "expected_sha256": h, "actual_sha256": digest(HIST / name), "matched": digest(HIST / name) == h} for name, h in seal["sha256"].items()]
    report["all_matched"] = not any(x["mismatches"] for x in report["manifests"].values()) and all(x["matched"] for x in report["seal_digests"])
    return report


def extract_docx(path):
    with ZipFile(path) as z:
        doc = ET.fromstring(z.read("word/document.xml"))
        paragraphs = []
        for i, p in enumerate(doc.iter(W + "p"), 1):
            txt = "".join(node.text or "" for node in p.iter() if node.tag in (W + "t", M + "t"))
            equations = ["".join(node.text or "" for node in equation.iter(M + "t")) for equation in p.iter(M + "oMath")]
            deleted = "".join(node.text or "" for node in p.iter(W + "delText"))
            comments = [x.get(W + "id") for x in p.iter(W + "commentRangeStart")]
            paragraphs.append({"paragraph": i, "text": txt, "equations": equations, "deleted_text": deleted, "comment_ids": comments})
        tables = []
        for ti, table in enumerate(doc.iter(W + "tbl"), 1):
            rows = []
            for row in table.findall(W + "tr"):
                rows.append(["\n".join("".join(t.text or "" for t in p.iter() if t.tag in (W + "t", M + "t")) for p in cell.findall(W + "p")) for cell in row.findall(W + "tc")])
            tables.append({"table": ti, "rows": rows})
        comments = []
        if "word/comments.xml" in z.namelist():
            cr = ET.fromstring(z.read("word/comments.xml"))
            for c in cr.findall(W + "comment"):
                comments.append({"id": c.get(W + "id"), "author": c.get(W + "author"), "date": c.get(W + "date"), "text": "\n".join("".join(t.text or "" for t in p.iter(W + "t")) for p in c.findall(W + "p"))})
        media = [{"member": n, "bytes": len(z.read(n)), "sha256": hashlib.sha256(z.read(n)).hexdigest()} for n in z.namelist() if n.startswith("word/media/")]
    return {"path": str(path), "sha256": digest(path), "bytes": path.stat().st_size, "paragraphs": paragraphs, "tables": tables, "comments": comments, "media": media}


def documents():
    downloads = Path("C:/Users/User/Downloads")
    desktop = Path("C:/Users/User/Desktop")
    paths = [downloads / "revision plan.docx", desktop / "The Value of Regime Information in RL Portfolio Choice.docx"]
    paths += sorted(downloads.glob("The Value of Regime Information*.docx"))
    paths += [ROOT / "Research_Review_and_Enhancement_Plan.docx"]
    catalog = []
    for i, path in enumerate(paths, 1):
        if not path.is_file():
            catalog.append({"path": str(path), "exists": False})
            continue
        obj = extract_docx(path)
        prefix = f"document_{i:02d}"
        write(prefix + ".json", obj)
        lines = [f"# {path.name}", "", f"Source: `{path}`", f"SHA-256: `{obj['sha256']}`", "", "Paragraph numbering includes all table-cell paragraphs in XML document order.", ""]
        for p in obj["paragraphs"]:
            if p["text"] or p["deleted_text"]:
                lines += [f"**P{p['paragraph']}** {p['text']}"]
                if p["deleted_text"]:
                    lines += [f"Tracked deleted text: {p['deleted_text']}"]
                if p["comment_ids"]:
                    lines += [f"Comment IDs: {', '.join(p['comment_ids'])}"]
                lines += [""]
        lines += ["## Comments", ""]
        for c in obj["comments"]:
            lines += [f"**ID {c['id']}** ({c['author']}; {c['date']}): {c['text']}", ""]
        write(prefix + ".md", "\n".join(lines))
        catalog.append({"path": str(path), "sha256": obj["sha256"], "bytes": obj["bytes"], "paragraph_count": len(obj["paragraphs"]), "table_count": len(obj["tables"]), "comment_count": len(obj["comments"]), "extracted_json": prefix + ".json", "extracted_md": prefix + ".md"})
    refs = []
    for directory in (ROOT, desktop, downloads):
        for name in ("IMPLEMENTED_METHODOLOGY_AUDIT.md", "METHODOLOGY_RECONCILIATION_ASSESSMENT.md", "CODEX_PAPER_REVISION_ROUND_1_PROMPT.md", "REVISION_PLAN.md"):
            p = directory / name
            refs.append({"path": str(p), "exists": p.is_file(), "sha256": digest(p) if p.is_file() else None})
    audit_hash = "3b8441de86105ad38024450ff3dc6256175b334a19fef176fba313c8065ccae3"
    write("document_catalog.json", {"documents": catalog, "references": refs, "audit_cited_manuscript_sha256": audit_hash, "matching_document_paths": [x["path"] for x in catalog if x.get("sha256") == audit_hash]})
    a = extract_docx(desktop / "The Value of Regime Information in RL Portfolio Choice.docx")
    b = extract_docx(downloads / "The Value of Regime Information in RL Portfolio Choice.docx")
    at = [p["text"] for p in a["paragraphs"]]
    bt = [p["text"] for p in b["paragraphs"]]
    matcher = difflib.SequenceMatcher(None, at, bt, autojunk=False)
    changes = []
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag != "equal":
            changes.append({"kind": tag, "audit_paragraphs": a["paragraphs"][a0:a1], "downloads_paragraphs": b["paragraphs"][b0:b1]})
    keywords = ("100,000", "2019", "regime", "PPO", "TD3", "macro", "permut", "60-coordinate", "two-state", "52", "covariance", "Sharpe", "80,000", "80th", "normaliz", "discount")
    mapped = []
    for p in a["paragraphs"]:
        if not p["text"] or not any(word.lower() in p["text"].lower() for word in keywords):
            continue
        scores = [(difflib.SequenceMatcher(None, p["text"], q["text"]).ratio(), q) for q in b["paragraphs"] if q["text"]]
        score, q = max(scores, key=lambda item: item[0])
        mapped.append({"audit_paragraph": p["paragraph"], "downloads_paragraph": q["paragraph"], "text_similarity": score, "audit_text": p["text"], "downloads_text": q["text"]})
    write("manuscript_content_map.json", {"audit_document_sha256": a["sha256"], "downloads_document_sha256": b["sha256"], "same_document_bytes": a["sha256"] == b["sha256"], "paragraph_sequence_changes": changes, "relevant_claim_map": mapped, "equation_text_included": True, "mapping_method": "paragraph-level sequence matching and highest text similarity; links are content evidence, not page-layout identity"})


def inventory():
    markers = []
    for directory in sorted((ROOT / "outputs").iterdir()):
        if not directory.is_dir() or directory.name.startswith("paper_revision_round1"):
            continue
        entries = []
        for p in sorted(directory.glob("*.json")):
            if not any(x in p.name for x in ("complete", "state", "registry", "seal", "record", "failure", "lock")):
                continue
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(obj, dict):
                    entries.append({"path": str(p.relative_to(ROOT)), "sha256": digest(p), "json_type": type(obj).__name__})
                    continue
                entries.append({"path": str(p.relative_to(ROOT)), "sha256": digest(p), "schema": obj.get("schema"), "status": obj.get("status"), "dates": {k: v for k, v in obj.items() if any(x in k.lower() for x in ("utc", "time", "date")) and isinstance(v, (str, int, float))}})
            except (ValueError, OSError):
                continue
        markers.append({"output_directory": str(directory.relative_to(ROOT)), "markers": entries})
    code = []
    for p in sorted((ROOT / "experiments").rglob("*.py")):
        if "_vendor" in p.parts or "paper_revision_round1" in p.parts:
            continue
        code.append({"path": str(p.relative_to(ROOT)), "sha256": digest(p), "bytes": p.stat().st_size})
    write("existing_experiment_inventory.json", {"output_families": markers, "source_versions": code, "no_existing_revision_namespace_before_this_round": True, "filesystem_mtimes_not_used_as_authenticated_execution_dates": True})


def historical():
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import numpy as np
    import pandas as pd
    from experiments.final_methodology_run.analysis import inference, daily, weekly_excess, sharpe
    from experiments.final_methodology_run.runtime import verify_jobs

    recorded = json.loads((HIST / "four_comparison_statistical_tests.json").read_text(encoding="utf-8"))
    comparisons = {}
    seed_rows = []
    for part in ("validation", "test"):
        inferred, _ = inference(part)
        saved = recorded.get(part, recorded)
        contrasts = {}
        for key, result in inferred.items():
            previous = saved[key]
            contrasts[key] = {"reproduced": result, "saved": previous, "estimate_abs_error": abs(result["estimate"] - previous["estimate"]), "ci_max_abs_error": max(abs(x-y) for x, y in zip(result["ci95"], previous["ci95"])), "p_abs_error": abs(result["centered_null_p"] - previous["centered_null_p"])}
        comparisons[part] = contrasts
        for seed in (11, 23, 47, 59, 71):
            a = daily(f"Q0_R0_seed{seed}_ensemble", part)
            b = daily(f"Q0_R1_seed{seed}_ensemble", part)
            if not a.date.equals(b.date):
                raise RuntimeError("historical daily clocks differ")
            x, y = weekly_excess(a), weekly_excess(b)
            seed_rows.append({"partition": part, "seed": seed, "daily_n": len(a), "weekly_n": len(x), "R0_weekly_excess_sharpe": float(sharpe(x)), "R1_weekly_excess_sharpe": float(sharpe(y)), "paired_increment": float(sharpe(y)-sharpe(x)), "first_date": str(a.date.iloc[0]), "last_date": str(a.date.iloc[-1])})
    jobs = verify_jobs()
    durations = [r["elapsed_seconds"] for r in jobs]
    runtime = {"jobs": jobs, "mean_seconds": statistics.mean(durations), "median_seconds": statistics.median(durations), "min_seconds": min(durations), "max_seconds": max(durations), "summed_seconds": sum(durations), "summed_hours": sum(durations)/3600, "15_new_SAC_jobs_process_hours_at_historical_mean": 15*statistics.mean(durations)/3600, "20_new_SAC_jobs_process_hours_at_historical_mean": 20*statistics.mean(durations)/3600, "two_worker_idealized_15_job_hours": 15*statistics.mean(durations)/7200, "two_worker_idealized_20_job_hours": 20*statistics.mean(durations)/7200, "caution": "Recorded process durations vary with hardware load and may omit previous interruptions; idealized concurrent estimates are not measured new-round completion forecasts."}
    cuda = {}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        cuda = {"name": p.name, "total_memory_bytes": p.total_memory, "current_free_bytes": free, "current_total_bytes": total}
    environment = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda, "cuda": cuda, "import_order": "torch before numpy/pandas", "environment": {x: os.environ.get(x) for x in ("KMP_DUPLICATE_LIB_OK", "CUBLAS_WORKSPACE_CONFIG")}}
    write("historical_fingerprint_reproduction.json", {"definition": "ISO weeks; portfolio and RF gross factors separately compounded then subtracted; sample SD; sqrt(52); average within-seed Sharpe differences", "bootstrap": "10000 synchronized circular stationary draws; mean block=4; default_rng(20260907); percentile CI; centered-null plus-one p", "seed_rows": seed_rows, "comparisons": comparisons})
    pd.DataFrame(seed_rows).to_csv(OUT / "historical_paired_seed_metrics.csv", index=False)
    write("historical_runtime_profile.json", runtime)
    write("environment.json", environment)
    print(json.dumps({"fingerprint": comparisons["test"]["R1_minus_R0"], "runtime": {k: v for k, v in runtime.items() if k != "jobs"}, "environment": environment}, indent=2))


def state_contract_checks():
    """Read-only teacher, paired stream, and date-boundary evidence."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import numpy as np
    import pandas as pd

    teacher_path = HIST / "teacher/common_training_teacher.pt"
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
    key = next(k for k in teacher if k.endswith("0.weight"))
    teacher_evidence = {"path": str(teacher_path.relative_to(ROOT)), "sha256": digest(teacher_path), "first_layer_key": key, "shape": list(teacher[key].shape), "new_channel_weight_nonzeros": int(torch.count_nonzero(teacher[key][:, 17:46])), "all_tensors_finite": all(bool(torch.isfinite(v).all()) for v in teacher.values())}
    pairs = []
    for seed in (11, 23, 47, 59, 71):
        a = torch.load(HIST / f"runs/Q0__R0__seed{seed}/latest_training_state.pt", map_location="cpu", weights_only=False)
        b = torch.load(HIST / f"runs/Q0__R1__seed{seed}/latest_training_state.pt", map_location="cpu", weights_only=False)
        aa, ba = a["agent"], b["agent"]
        pair = {"seed": seed, "gradient_steps": [aa["gradient_steps"], ba["gradient_steps"]], "environment_steps": [a["loop"]["env_steps"], b["loop"]["env_steps"]], "exploration_rng_exact": bool(torch.equal(aa["exploration_rng"], ba["exploration_rng"])), "replay_rng_exact": aa["buffer"]["rng"] == ba["buffer"]["rng"], "date_rng_exact": a["env"]["date_rng"] == b["env"]["date_rng"], "holdings_rng_exact": a["env"]["holdings_rng"] == b["env"]["holdings_rng"], "same_final_sampled_episode": all(a["env"][x] == b["env"][x] for x in ("offset", "ptr", "steps"))}
        for field in ("obs", "obs2"):
            x, y = aa["buffer"][field], ba["buffer"][field]
            pair[field + "_B_exact"] = bool(np.array_equal(x[:, :17], y[:, :17]))
            pair[field + "_R0_unused_and_score_exact_zero"] = bool(np.count_nonzero(x[:, 17:46]) == 0)
            pair[field + "_R1_reserved_exact_zero"] = bool(np.count_nonzero(y[:, 17:45]) == 0)
        pairs.append(pair)
        del a, b, aa, ba
    sig = pd.read_parquet(HIST / "stage1/stage1_signals.parquet")
    train = sig[(sig.signal_date <= "2013-12-31") & (sig.execution_date <= "2013-12-31")].reset_index(drop=True)
    n, length = len(train), 52
    maximum = n - length - 1
    rewarded = set()
    continuation = set()
    for start in range(maximum + 1):
        rewarded.update(range(start, start + length))
        continuation.add(start + length)
    bounds = {"training_decisions": n, "episode_weeks": length, "possible_start_min": 0, "possible_start_max": maximum, "rewarded_offset_min": min(rewarded), "rewarded_offset_max": max(rewarded), "rewarded_rows": len(rewarded), "last_rewarded_signal": str(train.signal_date.iloc[max(rewarded)].date()), "last_rewarded_execution": str(train.execution_date.iloc[max(rewarded)].date()), "continuation_only_offsets": sorted(continuation - rewarded), "last_continuation_signal": str(train.signal_date.iloc[-1].date()), "last_continuation_execution": str(train.execution_date.iloc[-1].date()), "reward_holding_end_rule": "ends=min(next_execution_index, searchsorted(2013-12-31, right)); all reward daily outcomes before training end", "teacher_uses_all_training_decisions": True, "score_normalization_uses_all_1174_training_signal_rows": True, "q_event_fit_is_separate_1173_target_set": True}
    write("historical_state_contract_checks.json", {"teacher": teacher_evidence, "paired_final_snapshots": pairs, "training_boundary": bounds, "interpretation": "Matching random-generator state and B replay demonstrate paired stream schedules; actions, rewards, previous-action channels and critic/actor parameters may diverge endogenously."})
    print(json.dumps({"teacher": teacher_evidence, "paired_snapshot_checks_all_true": all(v for row in pairs for k, v in row.items() if k.endswith("exact") or k.endswith("zero") or k == "same_final_sampled_episode"), "training_boundary": bounds}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("initial", "historical", "state_contracts", "final_integrity"), required=True)
    args = parser.parse_args()
    if args.phase in ("initial", "final_integrity"):
        obj = verify_manifests()
        write("historical_hashes_before.json" if args.phase == "initial" else "historical_hashes_after.json", obj)
        print(json.dumps({"all_matched": obj["all_matched"], "manifests": {k: {x: v[x] for x in ("count", "bytes", "mismatches")} for k, v in obj["manifests"].items()}}, indent=2))
        if not obj["all_matched"]:
            raise RuntimeError("historical authority hashes changed")
    if args.phase == "initial":
        documents()
        inventory()
    if args.phase == "historical":
        historical()
    if args.phase == "state_contracts":
        state_contract_checks()


if __name__ == "__main__":
    main()
