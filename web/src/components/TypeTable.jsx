import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import useHoverTip from "./HoverTip.jsx";

export const COLUMN_TYPES = [
  "continuous",
  "count",
  "binary",
  "categorical",
  "ordinal",
  "id",
  "constant",
  "text",
  "datetime",
];

const TYPE_HINTS = {
  continuous: {
    title: "连续型 · continuous",
    text: "可以取任意数值，能加减、求均值；均值差、t 检验、Pearson 相关都要求这一类。",
  },
  count: {
    title: "计数型 · count",
    text: "非负整数，表示次数或件数；可以当连续量处理，但小计数与过度离散要单独检查。",
  },
  binary: {
    title: "二分类 · binary",
    text: "只有两个取值，通常就是目标或分组变量；比例、两比例检验、卡方都从这里出发。",
  },
  categorical: {
    title: "类别型 · categorical",
    text: "无顺序的类别，只能数频数；不能求平均，组间比较用卡方或 Fisher 精确检验。",
  },
  ordinal: {
    title: "有序类别 · ordinal",
    text: "类别之间有顺序，但间距不可比；优先用秩相关、Mann-Whitney 这类秩方法。",
  },
  id: {
    title: "标识列 · id",
    text: "每行唯一，只用于去重或配对，不作为分析变量。",
  },
  constant: {
    title: "常量列 · constant",
    text: "整列只有一个取值，没有信息量，会被排除在分析之外。",
  },
  text: {
    title: "文本型 · text",
    text: "自由文本，需要先编码成类别或提取特征，才能进入检验。",
  },
  datetime: {
    title: "日期时间 · datetime",
    text: "时间点；截面数据里要先转成年限、时长或分段，再参与分析。",
  },
};

const HINT_WIDTH = 320;

const TYPE_TIP = (
  <>
    <div className="hover-tip-kicker">讲解 · 类型判定</div>
    <h4>类型决定能用哪些方法</h4>
    <ul>
      <li>
        <b>连续型</b>：能算均值、做 t 检验和相关。
      </li>
      <li>
        <b>二分类 / 类别型</b>：能算比例、做卡方或 Fisher。
      </li>
      <li>
        <b>类型改错</b>：方法就跟着错，所以改完要随「应用数据口径」一起生效。
      </li>
    </ul>
    <p className="hover-tip-foot">先确认类型，再谈方法。</p>
  </>
);

function TypeBadge({ type }) {
  const badgeRef = useRef(null);
  const showTimer = useRef(null);
  const hideTimer = useRef(null);
  const [position, setPosition] = useState(null);
  const hint = TYPE_HINTS[type];

  useEffect(
    () => () => {
      if (showTimer.current) window.clearTimeout(showTimer.current);
      if (hideTimer.current) window.clearTimeout(hideTimer.current);
    },
    [],
  );

  useEffect(() => {
    if (!position) return undefined;
    function hide() {
      setPosition(null);
    }
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    return () => {
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("resize", hide);
    };
  }, [position]);

  if (!hint) return <span className={`type-badge is-${type}`}>{type}</span>;

  function show() {
    if (hideTimer.current) window.clearTimeout(hideTimer.current);
    if (position) return;
    showTimer.current = window.setTimeout(() => {
      const rect = badgeRef.current?.getBoundingClientRect();
      if (!rect) return;
      let left = rect.right + 12;
      if (left + HINT_WIDTH > document.documentElement.clientWidth - 12) {
        left = Math.max(12, rect.left - HINT_WIDTH - 12);
      }
      const top = Math.min(Math.max(rect.top - 8, 12), window.innerHeight - 150);
      setPosition({ left: `${left}px`, top: `${top}px` });
    }, 220);
  }

  function hide() {
    if (showTimer.current) window.clearTimeout(showTimer.current);
    hideTimer.current = window.setTimeout(() => setPosition(null), 120);
  }

  return (
    <>
      <span
        ref={badgeRef}
        className={`type-badge is-${type} is-help`}
        tabIndex={0}
        onMouseEnter={show}
        onMouseLeave={hide}
        onFocus={show}
        onBlur={hide}
      >
        {type}
      </span>
      {position &&
        createPortal(
          <div className="type-hint" style={position} role="tooltip">
            <div className="type-hint-kicker">数据类型 · 讲解</div>
            <h4>{hint.title}</h4>
            <p>{hint.text}</p>
          </div>,
          document.body,
        )}
    </>
  );
}

export default function TypeTable({
  columns,
  draft,
  suggestions,
  onChange,
  onSuggest,
  onToggleAll,
  showAll,
  aiState,
  sourceFor,
}) {
  const visible = showAll ? columns : columns.slice(0, 5);
  const changed = Object.values(draft).filter(Boolean).length;
  const tip = useHoverTip();

  const aiChanged = new Set(
    columns
      .filter((column) => suggestions[column.name] && suggestions[column.name] !== column.auto_type)
      .map((column) => column.name),
  );

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>
            <button
              className="card-title-tip"
              type="button"
              onMouseEnter={(event) =>
                tip.start("type", event.currentTarget, {
                  content: TYPE_TIP,
                  delay: 400,
                  progress: true,
                  width: 360,
                })
              }
              onMouseLeave={tip.scheduleHide}
              onFocus={(event) =>
                tip.start("type", event.currentTarget, {
                  content: TYPE_TIP,
                  delay: 400,
                  progress: true,
                  width: 360,
                })
              }
              onBlur={tip.scheduleHide}
            >
              类型判定
            </button>
          </h2>
        </div>
        <div className="type-actions">
          {columns.length > 5 && (
            <button className="type-action" type="button" onClick={onToggleAll}>
              {showAll ? "收起全部列" : `查看全部 ${columns.length} 列`}
            </button>
          )}
          <button
            className="type-action is-primary"
            type="button"
            onClick={onSuggest}
            disabled={aiState.status === "loading"}
          >
            <span className="ai-dot" aria-hidden="true" />
            {aiState.status === "loading" ? "AI 正在判定…" : "使用 AI 自动判定数据类型"}
          </button>
        </div>
      </div>

      {aiState.status === "error" && aiState.message && (
        <p className="hint is-error" role="alert">
          {aiState.message}
        </p>
      )}

      <div className="type-table-wrap">
        <table className="type-table">
          <thead>
            <tr>
              <th>列名</th>
              <th>当前类型</th>
              <th>改为</th>
              <th>来源</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((column) => {
              const value = draft[column.name] ?? "";
              const effective = value || column.auto_type;
              return (
                <tr key={column.name} className={aiChanged.has(column.name) ? "is-ai-changed" : undefined}>
                  <td className="type-name">
                    <span className="type-name-text">{column.name}</span>
                    {aiChanged.has(column.name) && (
                      <span className="ai-change-note">
                        此变量的数据类型经 AI 判定后出现变化，原类型为 {column.auto_type}
                      </span>
                    )}
                  </td>
                  <td>
                    <TypeBadge type={effective} />
                  </td>
                  <td>
                    <select
                      className="type-select"
                      value={value}
                      onChange={(event) => onChange(column.name, event.target.value)}
                    >
                      <option value="">保持自动</option>
                      {COLUMN_TYPES.map((type) => (
                        <option key={type} value={type}>
                          {type}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="type-source">{sourceFor(column.name, value)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <p className="hint">
        已修改 {changed} 列；留空即保持自动类型。AI 只接收列名与少量样例，不发送全量数据。
      </p>
      {tip.card}
    </section>
  );
}
