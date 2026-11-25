# -*- coding: utf-8 -*-
"""阶段 5 · 方法卡预审循环（方案 A）。

链：agent1 设计 → agent3 预审 →（不通过）agent1 修订 1 轮 → agent3 重审
     →（仍不通过）回退程序方法卡 → 交给后续 agent2 脚本。
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import stage5_agents as agents
from . import stage5_review as review_mod
from . import stage5_agent2 as agent2
from . import stage5_script_review as script_review
from . import stage5_sandbox as sandbox


def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _summary_item(column: str, status: str, revisions: int, rounds: list[dict]) -> dict:
    return {
        "column": column,
        "status": status,
        "revisions": revisions,
        "rounds": [
            {
                "round": item["round"],
                "source": item["source"],
                "passed": bool(item["review"].get("passed")),
                "blocking_issues": item["review"].get("blocking_issues", []),
                "card_created_by": item["card"].get("created_by"),
                "reviewed_by": item["review"].get("reviewed_by"),
            }
            for item in rounds
        ],
    }


def _load_cached_final(
    stage5_dir: Path,
    task_cards: list[dict],
    facts: dict,
    knowledge_chars: int,
) -> dict | None:
    """最终方法卡与审查已存在且数据指纹一致时，直接复用，不再重跑修订与重审。"""
    cards = _load_json(stage5_dir / "method_cards.final.json")
    reviews = _load_json(stage5_dir / "reviews.final.json")
    rounds = _load_json(stage5_dir / "method_review_rounds.json")
    if not cards or not reviews or rounds is None:
        return None
    expected = {item["columns"][0] for item in task_cards}
    if {item.get("column") for item in cards} != expected:
        return None
    fingerprint = facts.get("data_fingerprint")
    if any(item.get("data_fingerprint") != fingerprint for item in cards):
        return None

    cards_md = stage5_dir / "method_cards.final.md"
    if not cards_md.exists():
        cards_md.write_text(
            "\n\n---\n\n".join(agents.render_method_card(card) for card in cards), encoding="utf-8"
        )
    reviews_md = stage5_dir / "reviews.final.md"
    if not reviews_md.exists():
        reviews_md.write_text(
            "\n\n---\n\n".join(review_mod.render_review(item) for item in reviews), encoding="utf-8"
        )

    return {
        "cards": cards,
        "reviews": reviews,
        "summaries": rounds,
        "knowledge_chars": knowledge_chars,
        "reused": True,
        "paths": {
            "cards": stage5_dir / "method_cards.final.json",
            "cards_md": cards_md,
            "reviews": stage5_dir / "reviews.final.json",
            "reviews_md": reviews_md,
            "rounds": stage5_dir / "method_review_rounds.json",
            "revision_raw": stage5_dir / "agent1_revision_raw.json",
            "review_raw": stage5_dir / "agent3_loop_raw.json",
        },
    }


def _review_one_column(
    task_card: dict,
    by_column: dict,
    card_by_column: dict,
    review_by_column: dict,
    prompt_facts: dict,
    knowledge_text: str,
    rules: dict,
    card_schema: dict,
    checklist: dict,
    review_schema: dict,
    max_revisions: int,
) -> tuple[dict, dict, dict, list[dict], list[dict]]:
    """单列的方法卡预审循环；返回值由主线程按列顺序合并。"""
    column = task_card["columns"][0]
    facts_column = by_column.get(column)
    if facts_column is None:
        raise ValueError(f"{column}: facts 里找不到对应列")

    rounds: list[dict] = []
    revision_attempts: list[dict] = []
    review_attempts: list[dict] = []

    card0 = card_by_column.get(column)
    review0 = review_by_column.get(column)
    if card0 is not None and review0 is not None:
        rounds.append({"round": 0, "source": "reused", "card": card0, "review": review0})
    else:
        projection = agents._filter_projection(prompt_facts, column)
        try:
            card0, attempts0 = agents.call_agent1(
                task_card, facts_column, projection, knowledge_text, rules, card_schema
            )
            review0, review_attempts0 = review_mod.call_agent3(
                card0, task_card, facts_column, checklist, review_schema
            )
            review_attempts.extend(review_attempts0)
            rounds.append({"round": 0, "source": "fresh", "card": card0, "review": review0})
        except Exception as exc:
            card0 = agents.mock_agent1(task_card, facts_column, rules)
            card0["created_by"] = "program_fallback"
            review0 = {
                "column": column,
                "passed": True,
                "blocking_issues": [],
                "reviewed_by": "program_fallback",
                "checks": [],
                "suggestions": [],
            }
            rounds.append({
                "round": 0,
                "source": "fallback_after_agent1_error",
                "card": card0,
                "review": review0,
                "error": str(exc),
            })

    final_card = card0
    final_review = review0
    revisions = 0
    status = "passed_round0" if review0.get("passed") else "failed"

    if not review0.get("passed") and max_revisions >= 1:
        projection = agents._filter_projection(prompt_facts, column)
        try:
            revised, rev_attempts = agents.revise_agent1(
                card0, review0, task_card, facts_column, projection, knowledge_text,
                rules, card_schema,
            )
            revision_attempts = rev_attempts
            revised_review, rev_review_attempts = review_mod.call_agent3(
                revised, task_card, facts_column, checklist, review_schema
            )
            review_attempts.extend(rev_review_attempts)
            rounds.append({"round": 1, "source": "revision", "card": revised, "review": revised_review})
            revisions = 1
            final_card, final_review = revised, revised_review
            status = "revised_passed" if revised_review.get("passed") else "revision_failed"
        except Exception as exc:
            rounds.append({
                "round": 1,
                "source": "revision_error",
                "card": card0,
                "review": {
                    "passed": False,
                    "blocking_issues": [f"agent1 修订失败：{exc}"],
                    "reviewed_by": "program",
                },
            })
            status = "revision_failed"

    if status in ("failed", "revision_failed"):
        fallback = agents.mock_agent1(task_card, facts_column, rules)
        fallback["created_by"] = "program_fallback"
        fallback_review, fallback_attempts = review_mod.call_agent3(
            fallback, task_card, facts_column, checklist, review_schema
        )
        review_attempts.extend(fallback_attempts)
        rounds.append({"round": 2, "source": "fallback", "card": fallback, "review": fallback_review})
        final_card, final_review = fallback, fallback_review
        status = "fallback_passed" if fallback_review.get("passed") else "failed"

    return (
        final_card,
        final_review,
        _summary_item(column, status, revisions, rounds),
        revision_attempts,
        review_attempts,
    )


def run_method_review_loop(
    session_dir: Path,
    max_revisions: int = 1,
    reuse_existing: bool = True,
) -> dict:
    """对每个可检验列跑方法卡预审循环；默认复用已有第一版卡与预审结果。"""
    stage5_dir = session_dir / "stage5"
    facts_path = stage5_dir / "facts.json"
    task_path = stage5_dir / "task_cards.json"
    prompt_path = stage5_dir / "facts.prompt.json"
    for path in (facts_path, task_path, prompt_path):
        if not path.exists():
            raise FileNotFoundError(f"缺少阶段 5 产物：{path}")

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    task_cards = json.loads(task_path.read_text(encoding="utf-8"))
    prompt_facts = json.loads(prompt_path.read_text(encoding="utf-8"))
    rules = json.loads(
        (Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json").read_text(encoding="utf-8")
    )
    manifest = agents.load_knowledge()
    knowledge_text, knowledge_chars = agents.assemble_knowledge(manifest)
    card_schema = agents.load_method_card_schema()
    checklist = review_mod.load_checklist()
    review_schema = review_mod.load_review_schema()

    by_column = {item["column"]: item for item in facts["columns"]}
    if not task_cards:
        (stage5_dir / "method_cards.final.json").write_text("[]", encoding="utf-8")
        (stage5_dir / "method_cards.final.md").write_text("没有列进入位置层检验（m<10 或全缺失）。", encoding="utf-8")
        (stage5_dir / "reviews.final.json").write_text("[]", encoding="utf-8")
        (stage5_dir / "reviews.final.md").write_text("没有列进入位置层检验（m<10 或全缺失）。", encoding="utf-8")
        (stage5_dir / "method_review_rounds.json").write_text("[]", encoding="utf-8")
        (stage5_dir / "agent1_revision_raw.json").write_text("{}", encoding="utf-8")
        (stage5_dir / "agent3_loop_raw.json").write_text("{}", encoding="utf-8")
        return {"cards": [], "reviews": [], "summaries": [], "paths": {}}

    if reuse_existing:
        cached = _load_cached_final(stage5_dir, task_cards, facts, knowledge_chars)
        if cached is not None:
            return cached

    existing_cards = _load_json(stage5_dir / "method_cards.ai.json") if reuse_existing else None
    existing_reviews = _load_json(stage5_dir / "reviews.ai.json") if reuse_existing else None
    card_by_column = {item["column"]: item for item in existing_cards or []}
    review_by_column = {item["column"]: item for item in existing_reviews or []}

    final_cards: list[dict] = []
    final_reviews: list[dict] = []
    summaries: list[dict] = []
    revision_raw: dict[str, list[dict]] = {}
    review_raw: dict[str, list[dict]] = {}

    workers = min(4, max(1, len(task_cards)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        reviewed = list(pool.map(
            lambda task_card: _review_one_column(
                task_card, by_column, card_by_column, review_by_column,
                prompt_facts, knowledge_text, rules, card_schema,
                checklist, review_schema, max_revisions,
            ),
            task_cards,
        ))
    for final_card, final_review, summary, revision_attempts, review_attempts in reviewed:
        final_card["data_fingerprint"] = facts["data_fingerprint"]
        final_cards.append(final_card)
        final_reviews.append(final_review)
        summaries.append(summary)
        column = final_card["column"]
        if revision_attempts:
            revision_raw[column] = revision_attempts
        if review_attempts:
            review_raw[column] = review_attempts

    final_cards_path = stage5_dir / "method_cards.final.json"
    final_cards_md = stage5_dir / "method_cards.final.md"
    final_reviews_path = stage5_dir / "reviews.final.json"
    final_reviews_md = stage5_dir / "reviews.final.md"
    rounds_path = stage5_dir / "method_review_rounds.json"
    revision_raw_path = stage5_dir / "agent1_revision_raw.json"
    review_raw_path = stage5_dir / "agent3_loop_raw.json"

    final_cards_path.write_text(json.dumps(final_cards, ensure_ascii=False, indent=2), encoding="utf-8")
    final_cards_md.write_text(
        "\n\n---\n\n".join(agents.render_method_card(card) for card in final_cards), encoding="utf-8"
    )
    final_reviews_path.write_text(json.dumps(final_reviews, ensure_ascii=False, indent=2), encoding="utf-8")
    final_reviews_md.write_text(
        "\n\n---\n\n".join(review_mod.render_review(item) for item in final_reviews), encoding="utf-8"
    )
    rounds_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    revision_raw_path.write_text(json.dumps(revision_raw, ensure_ascii=False, indent=2), encoding="utf-8")
    review_raw_path.write_text(json.dumps(review_raw, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "cards": final_cards,
        "reviews": final_reviews,
        "summaries": summaries,
        "knowledge_chars": knowledge_chars,
        "paths": {
            "cards": final_cards_path,
            "cards_md": final_cards_md,
            "reviews": final_reviews_path,
            "reviews_md": final_reviews_md,
            "rounds": rounds_path,
            "revision_raw": revision_raw_path,
            "review_raw": review_raw_path,
        },
    }


def _print_summary(result: dict) -> None:
    print("阶段 5 方法卡预审循环完成（最多 1 轮修订）")
    print(f"知识注入：{result['knowledge_chars']} 字符")
    for item in result["summaries"]:
        print(
            f"- {item['column']}：{item['status']}；修订 {item['revisions']} 轮；"
            f"rounds={len(item['rounds'])}"
        )
        for round_item in item["rounds"]:
            print(
                f"    round {round_item['round']}（{round_item['source']}）："
                f"{'通过' if round_item['passed'] else '不通过'}；"
                f"阻断 {len(round_item['blocking_issues'])} 条"
            )
    print(f"最终方法卡：{result['paths']['cards']}")
    print(f"最终审查：{result['paths']['reviews']}")
    print(f"轮次记录：{result['paths']['rounds']}")


def _activate_fallback(session_dir: Path, card: dict, stage5_dir: Path, rules: dict) -> tuple[dict, str]:
    from . import stage5_fallback

    fb = stage5_fallback.run_fallback(session_dir, card, rules)
    slug = agent2.script_slug(card["column"])
    result_path = stage5_dir / "results" / f"{slug}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    if result_path.exists():
        (stage5_dir / "results" / f"{slug}.agent2_failed.json").write_text(
            result_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
    result_path.write_text(Path(fb["result"]).read_text(encoding="utf-8"), encoding="utf-8")
    return fb, slug


def _script_one_column(
    card: dict,
    by_column: dict,
    session_dir: Path,
    input_schema: dict,
    result_schema: dict,
    script_checklist: dict,
    review_schema: dict,
    rules: dict,
    max_rounds: int,
) -> dict:
    """单列的 agent2 → agent3 → 沙箱链；返回值由主线程按列顺序合并。"""
    column = card["column"]
    facts_column = by_column[column]
    rounds: list[dict] = []
    saved = None
    review = None
    status = "failed"
    result_info = None
    agent2_attempts: list[dict] = []
    agent3_attempts: list[dict] = []

    try:
        code, attempts = agent2.call_agent2(card, input_schema, result_schema, script_checklist)
        agent2_attempts.append({"round": 0, "attempts": attempts})
        saved = agent2.save_script(session_dir, card, code)
    except Exception as exc:
        return {
            "summary": {"column": column, "status": "agent2_failed", "rounds": [], "error": str(exc)},
            "review": None,
            "script_item": None,
            "agent2_attempts": agent2_attempts,
            "agent3_attempts": agent3_attempts,
        }

    for round_no in range(1, max_rounds + 1):
        try:
            review, review_attempts = script_review.call_script_review(
                card, code, facts_column, script_checklist, input_schema, result_schema, review_schema
            )
        except Exception as exc:
            rounds.append({
                "round": round_no,
                "passed": False,
                "blocking_issues": [f"agent3 审查失败：{exc}"],
                "reviewed_by": "program",
            })
            status = "review_failed"
            break
        agent3_attempts.append({"round": round_no, "attempts": review_attempts})
        rounds.append({
            "round": round_no,
            "passed": bool(review.get("passed")),
            "blocking_issues": review.get("blocking_issues", []),
            "reviewed_by": review.get("reviewed_by"),
        })
        if review.get("passed"):
            status = "passed"
            break
        if round_no < max_rounds:
            try:
                code, rev_attempts = agent2.revise_agent2(
                    code, review, card, input_schema, result_schema, script_checklist
                )
                agent2_attempts.append({"round": round_no, "attempts": rev_attempts})
                saved = agent2.save_script(session_dir, card, code)
            except Exception as exc:
                rounds[-1]["error"] = str(exc)
                status = "revision_failed"
                break
        else:
            status = "review_failed"

    if status == "passed" and saved is not None:
        run = sandbox.run_script_for_card(session_dir, card, Path(saved["script"]), rules)
        result_info = {
            "ok": run["ok"],
            "returncode": run["returncode"],
            "output": str(run["output"]),
            "log": str(run["log"]),
            "timed_out": run["timed_out"],
        }
        status = "executed" if run["ok"] else "execution_failed"

    script_item = None
    if saved is not None:
        script_item = {
            "column": column,
            "script_path": str(saved["script"]),
            "slug": saved["slug"],
            "method_family": card["method_family"],
            "k_choice": card["k_choice"],
        }

    return {
        "summary": {
            "column": column,
            "status": status,
            "rounds": rounds,
            "script": str(saved["script"]) if saved else None,
            "result": result_info,
        },
        "review": review,
        "script_item": script_item,
        "agent2_attempts": agent2_attempts,
        "agent3_attempts": agent3_attempts,
    }


def run_script_chain(
    session_dir: Path,
    max_rounds: int = 3,
    auto_fallback: bool = True,
) -> dict:
    """agent2 生成脚本 → agent3 审脚本（最多 3 轮）→ 沙箱在 v1 上执行。"""
    stage5_dir = session_dir / "stage5"
    cards_path = stage5_dir / "method_cards.final.json"
    facts_path = stage5_dir / "facts.json"
    rules_path = Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json"
    for path in (cards_path, facts_path, rules_path):
        if not path.exists():
            raise FileNotFoundError(f"缺少阶段 5 产物：{path}")

    cards, card_source = agents.load_effective_cards(session_dir)
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    card_by_column = {item["column"]: item for item in cards}
    input_schema, result_schema, script_checklist = agent2.load_contracts()
    review_schema = script_review.load_review_schema()
    by_column = {item["column"]: item for item in facts["columns"]}

    summaries: list[dict] = []
    final_reviews: list[dict] = []
    script_items: list[dict] = []
    agent2_raw: dict[str, list[dict]] = {}
    agent3_raw: dict[str, list[dict]] = {}

    workers = min(4, max(1, len(cards)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chained = list(pool.map(
            lambda card: _script_one_column(
                card, by_column, session_dir, input_schema, result_schema,
                script_checklist, review_schema, rules, max_rounds,
            ),
            cards,
        ))
    for item in chained:
        summaries.append(item["summary"])
        if item["review"] is not None:
            final_reviews.append(item["review"])
        if item["script_item"] is not None:
            script_items.append(item["script_item"])
        column = item["summary"]["column"]
        if item["agent2_attempts"]:
            agent2_raw[column] = item["agent2_attempts"]
        if item["agent3_attempts"]:
            agent3_raw[column] = item["agent3_attempts"]

    if auto_fallback:
        failed = [
            item for item in summaries
            if item.get("status") in ("agent2_failed", "review_failed", "execution_failed")
        ]
        for item in failed:
            column = item["column"]
            card = card_by_column[column]
            try:
                fb, slug = _activate_fallback(session_dir, card, stage5_dir, rules)
                item["status"] = "fallback_executed" if fb["ok"] else "fallback_failed"
                item["fallback"] = {
                    "ok": fb["ok"],
                    "result": fb["result"],
                    "script": fb["script"],
                    "invariants": fb["invariants"],
                }
                agent2_script = item.get("script")
                script_items = [x for x in script_items if x["column"] != column]
                script_items.append({
                    "column": column,
                    "script_path": fb["script"],
                    "slug": slug,
                    "method_family": "chi_square_fallback",
                    "k_choice": card.get("k_choice"),
                    "status": "fallback",
                    "agent2_script_path": agent2_script,
                })
                final_reviews = [x for x in final_reviews if x.get("column") != column]
                final_reviews.append({
                    "column": column,
                    "passed": bool(fb["ok"]),
                    "blocking_issues": [] if fb["ok"] else ["回退脚本执行失败"],
                    "reviewed_by": "program_fallback",
                    "checks": [],
                    "suggestions": [],
                })
            except Exception as exc:
                item["status"] = "fallback_failed"
                item["fallback_error"] = str(exc)

    scripts_summary = stage5_dir / "scripts.ai.json"
    scripts_summary.write_text(json.dumps(script_items, ensure_ascii=False, indent=2), encoding="utf-8")
    reviews_path = stage5_dir / "script_reviews.final.json"
    reviews_md = stage5_dir / "script_reviews.final.md"
    reviews_path.write_text(json.dumps(final_reviews, ensure_ascii=False, indent=2), encoding="utf-8")
    reviews_md.write_text(
        "\n\n---\n\n".join(script_review.render_review(item) for item in final_reviews), encoding="utf-8"
    )
    rounds_path = stage5_dir / "script_rounds.json"
    rounds_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    agent2_raw_path = stage5_dir / "agent2_raw.json"
    agent2_raw_path.write_text(json.dumps(agent2_raw, ensure_ascii=False, indent=2), encoding="utf-8")
    agent3_raw_path = stage5_dir / "agent3_script_raw.json"
    agent3_raw_path.write_text(json.dumps(agent3_raw, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "summaries": summaries,
        "reviews": final_reviews,
        "scripts": script_items,
        "paths": {
            "scripts": scripts_summary,
            "reviews": reviews_path,
            "reviews_md": reviews_md,
            "rounds": rounds_path,
            "agent2_raw": agent2_raw_path,
            "agent3_raw": agent3_raw_path,
        },
    }


def _print_script_summary(result: dict) -> None:
    print("阶段 5 脚本链完成（agent2 → agent3 ×3 → 沙箱）")
    for item in result["summaries"]:
        print(f"- {item['column']}：{item['status']}；rounds={len(item['rounds'])}；script={item['script']}")
        for round_item in item["rounds"]:
            print(
                f"    round {round_item['round']}：{'通过' if round_item['passed'] else '不通过'}；"
                f"阻断 {len(round_item['blocking_issues'])} 条"
            )
        if item.get("result"):
            print(f"    result：ok={item['result']['ok']}；{item['result']['output']}")
    print(f"脚本摘要：{result['paths']['scripts']}")
    print(f"脚本审查：{result['paths']['reviews']}")
    print(f"轮次记录：{result['paths']['rounds']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段 5 方法卡预审 + 脚本链")
    parser.add_argument("session_dir", help="会话目录，需包含 stage5/facts.json 与 task_cards.json")
    parser.add_argument("--no-reuse", action="store_true", help="方法卡预审不复用已有 method_cards.ai.json / reviews.ai.json")
    parser.add_argument("--scripts", action="store_true", help="跑 agent2 → agent3 → 沙箱脚本链")
    args = parser.parse_args()
    if args.scripts:
        result = run_script_chain(Path(args.session_dir))
        _print_script_summary(result)
    else:
        result = run_method_review_loop(Path(args.session_dir), reuse_existing=not args.no_reuse)
        _print_summary(result)


if __name__ == "__main__":
    main()
