# -*- coding: utf-8 -*-
"""阶段 5 · F30–F32：冻结、复用与重新生成。

冻结目录：output/frozen/stage5/<key>/v<N>/
key 由 task_type + 列名 + 数据指纹 + n/m/K/行序/稀疏档决定；
同 key 已有 active 版本则复用；手动重新生成把旧版本标 superseded，再建新版本。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from .stage5_agent2 import script_slug
from . import stage5_agents as agents

ROOT = Path(__file__).resolve().parent.parent
FROZEN_ROOT = ROOT / "output" / "frozen" / "stage5"


def _load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"缺少文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def freeze_key(card: dict, facts_column: dict, facts: dict) -> str:
    payload = {
        "task_type": "position_uniformity",
        "column": card["column"],
        "data_fingerprint": facts["data_fingerprint"],
        "n": facts_column["n"],
        "m": facts_column["m"],
        "k": card.get("k_choice"),
        "row_order_semantics": facts["dataset"]["row_order_semantics"]["value"],
        "sparsity_hint": facts_column.get("sparsity_hint"),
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


def freeze_column(
    card: dict,
    facts: dict,
    facts_column: dict,
    result: dict,
    method_review: dict,
    script_review: dict,
    invariant: dict,
    explanation: str,
    script_path: Path,
) -> dict:
    key = freeze_key(card, facts_column, facts)
    base = FROZEN_ROOT / key
    active = _active_version(base)
    if active is not None:
        return {"column": card["column"], "key": key, "version": active.name, "path": active, "reused": True}

    versions = _versions(base)
    version = f"v{len(versions) + 1}"
    target = base / version
    target.mkdir(parents=True, exist_ok=True)

    _write_json(target / "method_card.json", card)
    _write_json(target / "result.json", result)
    _write_json(target / "method_review.json", method_review)
    _write_json(target / "script_review.json", script_review)
    _write_json(target / "invariants.json", invariant)
    (target / "script.py").write_text(script_path.read_text(encoding="utf-8"), encoding="utf-8")
    (target / "explanation.md").write_text(explanation, encoding="utf-8")

    meta = {
        "schema_version": "stage5.frozen.v1",
        "key": key,
        "version": version,
        "task_id": card["task_id"],
        "task_type": "position_uniformity",
        "column": card["column"],
        "data_fingerprint": facts["data_fingerprint"],
        "n": facts_column["n"],
        "m": facts_column["m"],
        "k": card.get("k_choice"),
        "e": card.get("expected_e"),
        "row_order_semantics": facts["dataset"]["row_order_semantics"]["value"],
        "sparsity_hint": facts_column.get("sparsity_hint"),
        "method_family": card.get("method_family"),
        "seed": 42,
        "status": "active",
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "files": [
            "meta.json",
            "method_card.json",
            "script.py",
            "result.json",
            "method_review.json",
            "script_review.json",
            "invariants.json",
            "explanation.md",
        ],
    }
    _write_json(target / "meta.json", meta)
    return {"column": card["column"], "key": key, "version": version, "path": target, "reused": False}


def regenerate(session_dir: Path, column: str) -> list[dict]:
    """把该列所有 active 冻结版本标记为 superseded。"""
    superseded: list[dict] = []
    if not FROZEN_ROOT.exists():
        return superseded
    for meta_path in FROZEN_ROOT.glob("*/v*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("column") == column and meta.get("status") == "active":
            meta["status"] = "superseded"
            meta["superseded_at"] = datetime.now().isoformat(timespec="seconds")
            meta["superseded_by"] = "manual_regenerate"
            _write_json(meta_path, meta)
            superseded.append({"column": column, "path": str(meta_path.parent), "version": meta.get("version")})
    return superseded


def run_freeze(session_dir: Path) -> dict:
    stage5 = session_dir / "stage5"
    cards, _ = agents.load_effective_cards(session_dir)
    facts = _load_json(stage5 / "facts.json")
    scripts = _load_json(stage5 / "scripts.ai.json")
    reviews = _load_json(stage5 / "reviews.final.json")
    script_reviews = _load_json(stage5 / "script_reviews.final.json")
    invariants = _load_json(stage5 / "invariants" / "report.json")
    explanations = _load_json(stage5 / "explanation.json")

    facts_by = {item["column"]: item for item in facts["columns"]}
    script_by = {item["column"]: item for item in scripts}
    review_by = {item["column"]: item for item in reviews}
    script_review_by = {item["column"]: item for item in script_reviews}
    invariant_by = {item["column"]: item for item in invariants.get("columns", [])}
    explanation_by = {item["column"]: item for item in explanations}

    results: list[dict] = []
    for card in cards:
        column = card["column"]
        script_item = script_by.get(column)
        explanation_item = explanation_by.get(column)
        if script_item is None or explanation_item is None:
            raise ValueError(f"{column}: 缺少脚本或解释")
        result_path = stage5 / "results" / f"{script_item.get('slug') or script_slug(column)}.json"
        explanation = Path(explanation_item["path"]).read_text(encoding="utf-8")
        frozen = freeze_column(
            card=card,
            facts=facts,
            facts_column=facts_by[column],
            result=_load_json(result_path),
            method_review=review_by.get(column, {}),
            script_review=script_review_by.get(column, {}),
            invariant=invariant_by.get(column, {}),
            explanation=explanation,
            script_path=Path(script_item["script_path"]),
        )
        results.append(frozen)

    index_path = stage5 / "frozen_index.json"
    _write_json(index_path, [
        {
            "column": item["column"],
            "key": item["key"],
            "version": item["version"],
            "path": str(item["path"]),
            "reused": item["reused"],
        }
        for item in results
    ])
    return {"frozen": results, "index": index_path}


def _print_summary(result: dict) -> None:
    print("阶段 5 冻结完成")
    for item in result["frozen"]:
        print(
            f"- {item['column']}: {item['key']}/{item['version']}；"
            f"{'复用已有冻结' if item['reused'] else '新建冻结'}；{item['path']}"
        )
    print(f"索引：{result['index']}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="阶段 5 F30–F32：冻结 / 复用 / 重新生成")
    parser.add_argument("session_dir", help="会话目录")
    parser.add_argument("--regenerate", help="把指定列的 active 冻结版本标记为 superseded")
    args = parser.parse_args()
    session_dir = Path(args.session_dir)
    if args.regenerate:
        items = regenerate(session_dir, args.regenerate)
        print("已标记 superseded：", items)
        return
    result = run_freeze(session_dir)
    _print_summary(result)


if __name__ == "__main__":
    main()
