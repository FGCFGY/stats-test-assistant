# -*- coding: utf-8 -*-
"""会话目录与版本记录（入口骨架最小版）。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

OUTPUT_ROOT = Path(__file__).resolve().parent.parent / "output" / "sessions"


def create_session(df: pd.DataFrame, source_name: str, encoding: str) -> Path:
    """为一次上传建立会话目录：v0 工作副本 + meta + versions。"""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    session_dir = OUTPUT_ROOT / timestamp
    suffix = 1
    while session_dir.exists():
        suffix += 1
        session_dir = OUTPUT_ROOT / f"{timestamp}-{suffix}"
    session_dir.mkdir(parents=True)

    df.to_csv(session_dir / "v0.csv", index=False, encoding="utf-8-sig")

    created_at = datetime.now().isoformat(timespec="seconds")
    meta = {
        "source_file": source_name,
        "encoding": encoding,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "created_at": created_at,
    }
    (session_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    versions = [{"version": "v0", "note": "上传后的原始工作副本", "created_at": created_at}]
    (session_dir / "versions.json").write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")
    return session_dir


def freeze_plan(session_dir: Path, plan_text: str, plan_meta: dict) -> None:
    """方案冻结：落盘 markdown 与 json，并登记版本。"""
    (session_dir / "plan.md").write_text(plan_text, encoding="utf-8")
    (session_dir / "plan.json").write_text(json.dumps(plan_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    versions_path = session_dir / "versions.json"
    versions = json.loads(versions_path.read_text(encoding="utf-8")) if versions_path.exists() else []
    versions.append({
        "version": "plan-v1",
        "note": "方案冻结",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    })
    versions_path.write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")
