# -*- coding: utf-8 -*-
"""阶段 6 · 整阶段冻结：类型、概括、伪值、转换、报告、解释、图表。"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

from . import stage6_facts

ROOT = Path(__file__).resolve().parent.parent
FROZEN_ROOT = ROOT / "output" / "frozen" / "stage6"


def _load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"缺少文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_key(facts: dict, transform: dict) -> str:
    payload = {
        "task_type": "univariate_profile",
        "data_fingerprint": facts["data_fingerprint"],
        "rules_version": facts["rules_version"],
        "columns": [
            {"column": item["column"], "type": item["type"]}
            for item in facts["columns"]
        ],
        "converted": sorted(item["column"] for item in (transform.get("columns") or [])),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _versions(base: Path) -> list[Path]:
    if not base.exists():
        return []
    return sorted(path for path in base.iterdir() if path.is_dir() and path.name.startswith("v"))


def _active_version(base: Path) -> Path | None:
    for path in _versions(base):
        meta_path = path / "meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("status") == "active":
            return path
    return None


def freeze(session_dir: Path) -> dict:
    stage6 = session_dir / "stage6"
    facts = _load_json(stage6 / "facts.json")
    transform = _load_json(stage6 / "transform.json")
    report = stage6 / "report.md"
    explanation = stage6 / "explanation.md"
    v2 = session_dir / "v2.csv"
    for path in (report, explanation, v2, stage6 / "missing_list_v2.json"):
        if not path.exists():
            raise FileNotFoundError(f"冻结前需要先完成：{path}")

    key = freeze_key(facts, transform)
    base = FROZEN_ROOT / key
    active = _active_version(base)
    if active is not None:
        return {"key": key, "version": active.name, "path": active, "reused": True}

    versions = _versions(base)
    version = f"v{len(versions) + 1}"
    target = base / version
    target.mkdir(parents=True, exist_ok=True)

    files: list[str] = []
    for name, source in (
        ("facts.json", stage6 / "facts.json"),
        ("transform.json", stage6 / "transform.json"),
        ("missing_list_v2.json", stage6 / "missing_list_v2.json"),
        ("report.md", report),
        ("explanation.md", explanation),
    ):
        shutil.copyfile(source, target / name)
        files.append(name)

    charts_dir = target / "charts"
    charts_dir.mkdir(exist_ok=True)
    for name in ("continuous_grid.png", "discrete_grid.png"):
        source = stage6 / "charts" / name
        if source.exists():
            shutil.copyfile(source, charts_dir / name)
            files.append(f"charts/{name}")

    meta = {
        "schema_version": "stage6.frozen.v1",
        "key": key,
        "version": version,
        "task_type": "univariate_profile",
        "session_id": session_dir.name,
        "data_fingerprint": facts["data_fingerprint"],
        "v2_fingerprint": stage6_facts._fingerprint(v2),
        "rules_version": facts["rules_version"],
        "rows": facts["dataset"]["n_rows"],
        "n_columns": len(facts["columns"]),
        "converted_columns": [item["column"] for item in transform.get("columns") or []],
        "status": "active",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "files": ["meta.json", *files],
    }
    (target / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    index_path = stage6 / "frozen_index.json"
    index_path.write_text(
        json.dumps({
            "key": key,
            "version": version,
            "path": str(target),
            "reused": False,
            "frozen_at": meta["frozen_at"],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"key": key, "version": version, "path": target, "reused": False}


def regenerate(session_dir: Path) -> list[dict]:
    """把本会话所有 active 的阶段 6 冻结标为 superseded。"""
    superseded: list[dict] = []
    if not FROZEN_ROOT.exists():
        return superseded
    for meta_path in FROZEN_ROOT.glob("*/v*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("session_id") == session_dir.name and meta.get("status") == "active":
            meta["status"] = "superseded"
            meta["superseded_at"] = datetime.now().isoformat(timespec="seconds")
            meta["superseded_by"] = "manual_regenerate"
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            superseded.append({"version": meta.get("version"), "path": str(meta_path.parent)})
    return superseded
