# -*- coding: utf-8 -*-
"""证据包落盘：evidence.json + report.md + data_profile.json。"""

from __future__ import annotations

import json
from pathlib import Path

from .models import ResultView, dataclass_to_dict
from .report import render_report


def write_evidence(result: ResultView, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    evidence_path = out / "evidence.json"
    report_path = out / "report.md"
    profile_path = out / "data_profile.json"

    payload = dataclass_to_dict(result)
    payload["method_card"] = payload.pop("method", None)
    context_payload = payload.pop("context", {})
    context_payload["group"] = result.facts.get("group")
    context_payload["variable"] = result.facts.get("variable")
    payload["analysis_context"] = context_payload
    payload["analysis_sample"] = payload.pop("sample_flow", {})
    payload["run_status"] = "blocked" if result.result is None else "ok"

    evidence_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path.write_text(render_report(result), encoding="utf-8")
    profile_path.write_text(
        json.dumps(dataclass_to_dict(result.context), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "evidence": evidence_path,
        "report": report_path,
        "data_profile": profile_path,
    }
