import { Fragment, useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { applySettings, fetchPreview, fetchTargets, suggestTypes } from "../api/client.js";
import useHoverTip from "../components/HoverTip.jsx";
import Stepper from "../components/Stepper.jsx";
import TopBar from "../components/TopBar.jsx";
import TypeTable from "../components/TypeTable.jsx";
import { useSession } from "../state/SessionContext.jsx";

const NON_TARGET_TYPES = new Set(["id", "text", "datetime", "constant"]);

const APPLY_STEPS = ["类型判定", "数据与口径", "目标与正类"];

const PREVIEW_TIP = (
  <>
    <div className="hover-tip-kicker">讲解 · 数据预览</div>
    <h4>先看原始表，再谈口径</h4>
    <ul>
      <li>
        <b>只读预览</b>：不改数据，只看列名、取值和缺失长什么样。
      </li>
      <li>
        <b>前 20 行</b>：够判断字段形态，不在这里做任何统计推断。
      </li>
      <li>
        <b>口径在下方</b>：去重、哨兵码、类型都在下面的卡片里设置。
      </li>
    </ul>
    <p className="hover-tip-foot">先看清原始数据，后面的口径才有依据。</p>
  </>
);

const TARGET_TIP = (
  <>
    <div className="hover-tip-kicker">讲解 · 目标与正类</div>
    <h4>目标与正类决定比较方向</h4>
    <ul>
      <li>
        <b>目标列</b>：必须是二分类列，确认后才写入 A_i。
      </li>
      <li>
        <b>正类换边</b>：均值差、比例差和结论方向都会跟着反过来。
      </li>
      <li>
        <b>目标缺失</b>：缺失行会被排除，分析样本量随之变化。
      </li>
    </ul>
    <p className="hover-tip-foot">方向定错，后面算得再准也没用。</p>
  </>
);

const KAIDING_TIP = (
  <>
    <div className="hover-tip-kicker">讲解 · 数据口径</div>
    <h4>口径决定这次到底在比较谁</h4>
    <ul>
      <li>
        <b>目标与正类</b>：正类换边，均值差和结论方向就跟着反过来。
      </li>
      <li>
        <b>去重与哨兵码</b>：样本一变，p 值和置信区间都不能沿用。
      </li>
      <li>
        <b>类型判定</b>：连续还是分类，决定这次能用哪些检验。
      </li>
    </ul>
    <p className="hover-tip-foot">口径不是准备工作，它本身就是结论的一部分。</p>
  </>
);

const DEDUP_TIP = (
  <>
    <div className="hover-tip-kicker">讲解 · 行级去重</div>
    <h4>重复行会改变样本</h4>
    <ul>
      <li>
        <b>完全重复</b>：所有列取值都一样的行，可能是录入重复，也可能是真实记录。
      </li>
      <li>
        <b>剔除</b>：认为重复行没有意义，样本量会变小。
      </li>
      <li>
        <b>保留</b>：认为重复行代表多次观测，但独立性会被稀释。
      </li>
    </ul>
    <p className="hover-tip-foot">去重按原始值判断，发生在哨兵码转换之前。</p>
  </>
);

const DEDUP_DROP_TIP = (
  <>
    <h4 className="hover-tip-title">剔除重复行</h4>
    <p className="hover-tip-text">您认为此数据集中的完全重复行是没有意义的。</p>
  </>
);

const DEDUP_KEEP_TIP = (
  <>
    <h4 className="hover-tip-title">保留重复行</h4>
    <p className="hover-tip-text">您认为此数据集中的完全重复行是有含义的。</p>
  </>
);

const SENTINEL_TIP = (
  <>
    <h4 className="hover-tip-title">哨兵码是什么</h4>
    <p className="hover-tip-text">
      数据里用特殊数值表示缺失，例如 96、98、-1。开启后先把这些值当作缺失，再计算样本量与检验。
    </p>
  </>
);

const SENTINEL_GLOBAL_TIP = (
  <>
    <h4 className="hover-tip-title">全局哨兵码</h4>
    <p className="hover-tip-text">
      对整个数据集生效：所有列中等于这些数值的格子都会转为 NaN（缺失），不区分列。
    </p>
  </>
);

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

function Preview({ state, onRetry }) {
  if (state.status === "loading") {
    return (
      <div className="load-status is-loading" role="status">
        <b>正在读取数据预览…</b>
      </div>
    );
  }
  if (state.status === "error") {
    return (
      <div className="load-status is-error" role="alert">
        <b>预览失败</b>
        <span>{state.error}</span>
        <button className="btn btn-secondary" type="button" onClick={onRetry}>
          重试
        </button>
      </div>
    );
  }
  if (!state.data) return null;

  const { rows, columns, n_total_raw } = state.data;
  return (
    <div className="table-wrap">
      <table className="preview-table">
        <thead>
          <tr>
            {columns.map((name) => (
              <th key={name}>{name}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {columns.map((name) => (
                <td key={name}>{row[name] === null || row[name] === undefined ? "—" : String(row[name])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="table-note">
        仅展示前 {formatCount(rows.length)} 行，共 {formatCount(n_total_raw)} 行。
      </p>
    </div>
  );
}

export default function DataPage() {
  const navigate = useNavigate();
  const { sessionId, context, status, error, adopt, clear } = useSession();
  const tip = useHoverTip();
  const kaiCardRef = useRef(null);

  const [previewState, setPreviewState] = useState({ status: "idle", data: null, error: null });
  const [previewOpen, setPreviewOpen] = useState(false);
  const [targetsState, setTargetsState] = useState({ status: "idle", data: null, message: "" });
  const [target, setTarget] = useState("");
  const [positive, setPositive] = useState("");
  const [dedupMode, setDedupMode] = useState("keep");
  const [duplicateId, setDuplicateId] = useState("");
  const [sentinelEnabled, setSentinelEnabled] = useState(false);
  const [sentinelText, setSentinelText] = useState("96,98,-1,0");
  const [overrides, setOverrides] = useState({});
  const [overrideDrafts, setOverrideDrafts] = useState({});
  const [overrideError, setOverrideError] = useState("");
  const [overrideOpen, setOverrideOpen] = useState(false);
  const [typeDraft, setTypeDraft] = useState({});
  const [suggestions, setSuggestions] = useState({});
  const [showAllTypes, setShowAllTypes] = useState(false);
  const [aiState, setAiState] = useState({ status: "idle", message: "" });
  const [applyState, setApplyState] = useState({ status: "idle", message: "" });

  // A 变化后，所有控件回填到最新生效口径
  useEffect(() => {
    if (!context) return;
    const settings = context.settings;
    setTarget(context.target.column);
    setPositive(String(context.target.positive ?? ""));
    setDedupMode(settings.dedup_mode);
    setDuplicateId(settings.duplicate_id_column ?? "");
    setSentinelEnabled(settings.sentinel_enabled);
    setSentinelText(
      settings.sentinel_codes.length ? settings.sentinel_codes.join(",") : "96,98,-1,0",
    );
    setOverrides(settings.sentinel_overrides ?? {});
    setOverrideDrafts(
      Object.fromEntries(
        Object.entries(settings.sentinel_overrides ?? {}).map(([name, codes]) => [name, codes.join(",")]),
      ),
    );
    setOverrideError("");
    setTypeDraft(settings.type_overrides ?? {});
    setSuggestions({});
  }, [context]);

  useEffect(() => {
    if (!sessionId) return undefined;
    let alive = true;
    setTargetsState({ status: "loading", data: null, message: "" });
    fetchTargets(sessionId)
      .then((data) => {
        if (alive) setTargetsState({ status: "ready", data, message: "" });
      })
      .catch((err) => {
        if (alive) setTargetsState({ status: "error", data: null, message: err.message });
      });
    return () => {
      alive = false;
    };
  }, [sessionId, context?.dataset_instance_id]);

  useEffect(() => {
    if (!sessionId) return undefined;
    let alive = true;
    setPreviewState({ status: "loading", data: null, error: null });
    fetchPreview(sessionId, 20, duplicateId || null)
      .then((data) => {
        if (alive) setPreviewState({ status: "ready", data, error: null });
      })
      .catch((err) => {
        if (alive) setPreviewState({ status: "error", data: null, error: err.message });
      });
    return () => {
      alive = false;
    };
  }, [sessionId, duplicateId]);

  function reloadPreview() {
    if (!sessionId) return;
    setPreviewState({ status: "loading", data: null, error: null });
    fetchPreview(sessionId, 20, duplicateId || null)
      .then((data) => setPreviewState({ status: "ready", data, error: null }))
      .catch((err) => setPreviewState({ status: "error", data: null, error: err.message }));
  }

  function parseSentinel() {
    if (!sentinelEnabled) return { codes: [], overrides: {} };
    const codes = sentinelText
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean)
      .map(Number);
    if (codes.some((code) => Number.isNaN(code))) {
      throw new Error("哨兵码必须是逗号分隔的整数，例如 96,98,-1,0。");
    }
    if (codes.length === 0 && Object.keys(overrides).length === 0) {
      throw new Error("全局哨兵码为空：请填写整数，或先在列级覆盖里设置至少一列。");
    }
    return { codes, overrides };
  }

  function markDirty() {
    setApplyState((previous) =>
      previous.status === "idle" ? previous : { status: "idle", message: "" },
    );
  }

  function applyOverride(name) {
    markDirty();
    const raw = (overrideDrafts[name] ?? "").trim();
    if (!raw) {
      setOverrides((previous) => {
        const next = { ...previous };
        delete next[name];
        return next;
      });
      setOverrideError("");
      return;
    }
    const codes = raw
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean)
      .map(Number);
    if (codes.length === 0 || codes.some((code) => Number.isNaN(code))) {
      setOverrideError(`${name}：请输入逗号分隔的整数，例如 96,-1。`);
      return;
    }
    setOverrides((previous) => ({ ...previous, [name]: codes }));
    setOverrideError("");
  }

  async function handleApply() {
    if (!context || !sessionId) return;
    let sentinel;
    try {
      sentinel = parseSentinel();
    } catch (err) {
      setApplyState({ status: "error", message: err.message });
      return;
    }

    const payload = {
      dedup_mode: dedupMode,
      duplicate_id_column: dedupMode === "drop" ? duplicateId || null : null,
      sentinel_enabled: sentinelEnabled,
      sentinel_codes: sentinel.codes,
      sentinel_overrides: sentinel.overrides,
      type_overrides: Object.fromEntries(
        Object.entries(typeDraft).filter(([, value]) => value),
      ),
      target,
      positive: positive === "" ? null : positive,
    };

    setApplyState({ status: "loading", message: "正在应用数据口径…" });
    const startedAt = Date.now();
    try {
      const result = await applySettings(sessionId, payload);
      // 让三节点进度条至少走完一轮，再切到完成态
      const rest = 1300 - (Date.now() - startedAt);
      if (rest > 0) await new Promise((resolve) => window.setTimeout(resolve, rest));
      adopt({ session_id: sessionId, context: result.context });
      setApplyState({
        status: "done",
        message: result.a_changed ? "A_i 已更新：旧方案与结果已清空。" : "A_i 未变化。",
      });
    } catch (err) {
      setApplyState({ status: "error", message: err.message });
    }
  }

  async function handleSuggest() {
    if (!sessionId) return;
    setAiState({ status: "loading", message: "" });
    try {
      const data = await suggestTypes(sessionId);
      setSuggestions(data.suggestions);
      setTypeDraft((draft) => ({ ...draft, ...data.suggestions }));
      markDirty();
      setAiState({ status: "done", message: data.message });
    } catch (err) {
      setAiState({ status: "error", message: err.message });
    }
  }

  if (status === "loading" && !context) {
    return (
      <>
        <TopBar note="Step 01 · 数据与口径" />
        <main className="container page">
          <div className="status-card" role="status">
            <h2>正在读取会话…</h2>
          </div>
        </main>
      </>
    );
  }

  if (!sessionId || !context) {
    return (
      <>
        <TopBar note="Step 01 · 数据与口径" />
        <main className="container page">
          <div className="status-card">
            <h2>{status === "error" ? "会话读取失败" : "还没有载入数据"}</h2>
            <p>{status === "error" ? error : "请先上传 CSV 或载入示例数据，再确认数据与口径。"}</p>
            <Link className="btn btn-primary" to="/">
              回到上传
            </Link>
          </div>
        </main>
      </>
    );
  }

  const candidates = targetsState.data?.candidates ?? [];
  const selectedCandidate = candidates.find((item) => item.column === target) ?? null;
  const targetOptions = candidates.length
    ? candidates.map((item) => ({ name: item.column }))
    : context.columns
        .filter((column) => column.n_unique === 2 && !NON_TARGET_TYPES.has(column.type))
        .map((column) => ({ name: column.name }));
  if (!targetOptions.some((column) => column.name === context.target.column)) {
    targetOptions.unshift({ name: context.target.column });
  }

  const sameTarget = target === context.target.column;
  const positiveOptions = selectedCandidate
    ? [selectedCandidate.positive, selectedCandidate.negative]
    : sameTarget
      ? [
          {
            value: context.target.positive,
            label: context.target.positive_label,
            n: context.target.n_positive,
          },
          {
            value: context.target.negative,
            label: context.target.negative_label,
            n: context.target.n_negative,
          },
        ]
      : [];
  const targetLabels = positiveOptions.map((item) => item.label);
  const missingRate = selectedCandidate
    ? selectedCandidate.n_missing / Math.max(1, selectedCandidate.n_total)
    : 0;
  const positiveShare = selectedCandidate
    ? (selectedCandidate.positive.n /
        Math.max(1, selectedCandidate.positive.n + selectedCandidate.negative.n)) *
      100
    : 0;
  const busy = applyState.status === "loading";

  const duplicates = previewState.data?.duplicates;
  let duplicateHint = "正在统计重复行…";
  if (duplicates) {
    const full = formatCount(duplicates.full);
    duplicateHint =
      duplicates.with_ignore === null || duplicates.with_ignore === undefined
        ? `全列完全重复 ${full} 行；去重按原始值判断，发生在哨兵转换之前。`
        : `全列完全重复 ${full} 行；忽略 ${duplicates.ignore_column} 后重复 ${formatCount(
            duplicates.with_ignore,
          )} 行。`;
  }

  function sourceFor(name, value) {
    if (!value) return name === context.target.column ? "目标列" : "自动";
    if (suggestions[name] === value) return "AI 建议";
    if (
      context.settings.type_overrides[name] === value &&
      context.settings.type_override_sources[name] === "llm"
    ) {
      return "AI 建议";
    }
    return "人工";
  }

  return (
    <>
      <TopBar note="Step 01 · 数据与口径" />

      <main className="container page">
        <div className="page-head">
          <Link className="back-link" to="/">
            ← 返回首页
          </Link>
          <p className="kicker">STEP 01 · DATA</p>
          <h1>数据与口径</h1>
          <p className="lede">确认目标、类型、去重与哨兵值，确定本次分析最基本的数据口径。</p>
          <Stepper active={0} />
        </div>

        <section className="card preview-card">
          <div className="preview-head">
            <div>
              <h2>
                <button
                  className="card-title-tip"
                  type="button"
                  onMouseEnter={(event) =>
                    tip.start("preview", event.currentTarget, {
                      content: PREVIEW_TIP,
                      delay: 400,
                      progress: true,
                      width: 360,
                    })
                  }
                  onMouseLeave={tip.scheduleHide}
                  onFocus={(event) =>
                    tip.start("preview", event.currentTarget, {
                      content: PREVIEW_TIP,
                      delay: 400,
                      progress: true,
                      width: 360,
                    })
                  }
                  onBlur={tip.scheduleHide}
                >
                  数据预览
                </button>
              </h2>
              <p className="preview-summary-sub">原始表只读；展开查看前 20 行。</p>
            </div>
            <span className="card-note">前 20 行 · 原始表</span>
          </div>

          <button
            className={`preview-toggle${previewOpen ? " is-open" : ""}`}
            type="button"
            aria-expanded={previewOpen}
            aria-controls="preview-body"
            onClick={() => setPreviewOpen((value) => !value)}
          >
            {previewOpen ? "收起原始数据预览" : "点击展开查看原始数据预览"}
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M6 9l6 6 6-6" />
            </svg>
          </button>

          {previewOpen && (
            <div className="preview-body" id="preview-body">
              <Preview state={previewState} onRetry={reloadPreview} />
            </div>
          )}
        </section>

        <TypeTable
          columns={context.columns}
          draft={typeDraft}
          suggestions={suggestions}
          showAll={showAllTypes}
          aiState={aiState}
          onChange={(name, value) => {
            markDirty();
            setTypeDraft((draft) => ({ ...draft, [name]: value }));
          }}
          onSuggest={handleSuggest}
          onToggleAll={() => setShowAllTypes((value) => !value)}
          sourceFor={sourceFor}
        />

        <div className="bottom-grid">
          <section className="card" ref={kaiCardRef}>
            <div className="card-head">
              <h2>
                <button
                  className="card-title-tip"
                  type="button"
                  onMouseEnter={(event) =>
                    tip.start("kai", event.currentTarget, {
                      content: KAIDING_TIP,
                      delay: 600,
                      progress: true,
                      width: 380,
                    })
                  }
                  onMouseLeave={tip.scheduleHide}
                  onFocus={(event) =>
                    tip.start("kai", event.currentTarget, {
                      content: KAIDING_TIP,
                      delay: 600,
                      progress: true,
                      width: 380,
                    })
                  }
                  onBlur={tip.scheduleHide}
                >
                  数据口径
                </button>
              </h2>
              <span className="card-note">{dedupMode === "drop" ? "剔除重复" : "保留重复"}</span>
            </div>

            <div className="module-box">
              <div className="module-head">
                <button
                  className="module-title-tip"
                  type="button"
                  onMouseEnter={(event) =>
                    tip.start("dedup", kaiCardRef.current ?? event.currentTarget, {
                      content: DEDUP_TIP,
                      delay: 400,
                      progress: true,
                      width: 360,
                    })
                  }
                  onMouseLeave={tip.scheduleHide}
                  onFocus={(event) =>
                    tip.start("dedup", kaiCardRef.current ?? event.currentTarget, {
                      content: DEDUP_TIP,
                      delay: 400,
                      progress: true,
                      width: 360,
                    })
                  }
                  onBlur={tip.scheduleHide}
                >
                  行级去重
                </button>
              </div>
              <div className="segmented segmented-wide">
                <button
                  type="button"
                  className={dedupMode === "drop" ? "is-active" : ""}
                  aria-pressed={dedupMode === "drop"}
                  onClick={() => {
                    markDirty();
                    setDedupMode("drop");
                  }}
                  onMouseEnter={(event) =>
                    tip.start("dedup-drop", event.currentTarget, { content: DEDUP_DROP_TIP })
                  }
                  onMouseLeave={tip.scheduleHide}
                  onFocus={(event) =>
                    tip.start("dedup-drop", event.currentTarget, { content: DEDUP_DROP_TIP })
                  }
                  onBlur={tip.scheduleHide}
                >
                  剔除重复行
                </button>
                <button
                  type="button"
                  className={dedupMode === "keep" ? "is-active" : ""}
                  aria-pressed={dedupMode === "keep"}
                  onClick={() => {
                    markDirty();
                    setDedupMode("keep");
                    setDuplicateId("");
                  }}
                  onMouseEnter={(event) =>
                    tip.start("dedup-keep", event.currentTarget, { content: DEDUP_KEEP_TIP })
                  }
                  onMouseLeave={tip.scheduleHide}
                  onFocus={(event) =>
                    tip.start("dedup-keep", event.currentTarget, { content: DEDUP_KEEP_TIP })
                  }
                  onBlur={tip.scheduleHide}
                >
                  保留重复行
                </button>
              </div>

              <label className="field">
                <span>判断重复的 ID 列</span>
                <select
                  value={duplicateId}
                  disabled={dedupMode === "keep"}
                  onChange={(event) => {
                    markDirty();
                    setDuplicateId(event.target.value);
                  }}
                >
                  <option value="">无 ID 列（按全部列判断）</option>
                  {context.columns.map((column) => (
                    <option key={column.name} value={column.name}>
                      {column.name}
                    </option>
                  ))}
                </select>
              </label>
              <p className="hint">{duplicateHint}</p>
            </div>

            <div className="module-box">
              <div className="module-head">
                <button
                  className="module-title-tip"
                  type="button"
                  onMouseEnter={(event) =>
                    tip.start("sentinel", kaiCardRef.current ?? event.currentTarget, {
                      content: SENTINEL_TIP,
                      delay: 400,
                      progress: true,
                      width: 360,
                    })
                  }
                  onMouseLeave={tip.scheduleHide}
                  onFocus={(event) =>
                    tip.start("sentinel", kaiCardRef.current ?? event.currentTarget, {
                      content: SENTINEL_TIP,
                      delay: 400,
                      progress: true,
                      width: 360,
                    })
                  }
                  onBlur={tip.scheduleHide}
                >
                  启用哨兵码排除
                </button>
                <button
                  type="button"
                  role="switch"
                  aria-checked={sentinelEnabled}
                  className={sentinelEnabled ? "toggle is-on" : "toggle"}
                  onClick={() => {
                    markDirty();
                    setSentinelEnabled((value) => !value);
                  }}
                >
                  <span />
                </button>
              </div>

              <label
                className="field"
                onMouseEnter={(event) =>
                  tip.start("sentinel-global", event.currentTarget, {
                    content: SENTINEL_GLOBAL_TIP,
                  })
                }
                onMouseLeave={tip.scheduleHide}
              >
                <span>全局哨兵码（逗号分隔）</span>
                <input
                  type="text"
                  value={sentinelText}
                  disabled={!sentinelEnabled}
                  onChange={(event) => {
                    markDirty();
                    setSentinelText(event.target.value);
                  }}
                />
              </label>

              <div className="field">
                <span>列级覆盖（只对指定列生效）</span>
                <button
                  className={`override-toggle${overrideOpen ? " is-open" : ""}`}
                  type="button"
                  aria-expanded={overrideOpen}
                  disabled={!sentinelEnabled}
                  onClick={() => {
                    const next = !overrideOpen;
                    setOverrideOpen(next);
                    if (next) {
                      setOverrideDrafts(
                        Object.fromEntries(
                          Object.entries(overrides).map(([name, codes]) => [name, codes.join(",")]),
                        ),
                      );
                      setOverrideError("");
                    }
                  }}
                >
                  {Object.keys(overrides).length
                    ? `设置列级覆盖 · 已设置 ${Object.keys(overrides).length} 列`
                    : "设置列级覆盖（按列指定哨兵码）"}
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M6 9l6 6 6-6" />
                  </svg>
                </button>

                {overrideOpen && (
                  <div className="override-panel">
                    <div className="override-row override-row-head">
                      <span>列名</span>
                      <span>该列的哨兵码（逗号分隔）</span>
                      <span>操作</span>
                    </div>
                    <div className="override-scroll">
                      {context.columns.map((column) => (
                        <div
                          className={`override-row${overrides[column.name] ? " is-set" : ""}`}
                          key={column.name}
                        >
                          <span className="override-name" title={column.name}>
                            {column.name}
                            {overrides[column.name] ? <i>已设置</i> : null}
                          </span>
                          <input
                            type="text"
                            value={overrideDrafts[column.name] ?? ""}
                            placeholder="例如 96,-1"
                            onChange={(event) =>
                              setOverrideDrafts((draft) => ({
                                ...draft,
                                [column.name]: event.target.value,
                              }))
                            }
                          />
                          <button
                            className="override-apply"
                            type="button"
                            onClick={() => applyOverride(column.name)}
                          >
                            确定
                          </button>
                        </div>
                      ))}
                    </div>
                    {overrideError && <p className="override-error">{overrideError}</p>}
                  </div>
                )}
              </div>
              <p className="hint">默认关闭；只有确认这些码表示缺失时才开启。</p>

              <div className="module-actions">
                <button
                  className="module-clear"
                  type="button"
                  disabled={!sentinelEnabled || !sentinelText.trim()}
                  onClick={() => {
                    markDirty();
                    setSentinelText("");
                  }}
                >
                  一键清空全局哨兵码
                </button>
                <button
                  className="module-clear"
                  type="button"
                  disabled={!Object.keys(overrides).length}
                  onClick={() => {
                    markDirty();
                    setOverrides({});
                    setOverrideDrafts({});
                    setOverrideError("");
                  }}
                >
                  一键清空列级覆盖
                </button>
              </div>
            </div>
          </section>

          <section className="card">
            <div className="card-head">
              <h2>
                <button
                  className="card-title-tip"
                  type="button"
                  onMouseEnter={(event) =>
                    tip.start("target", event.currentTarget, {
                      content: TARGET_TIP,
                      delay: 400,
                      progress: true,
                      width: 360,
                    })
                  }
                  onMouseLeave={tip.scheduleHide}
                  onFocus={(event) =>
                    tip.start("target", event.currentTarget, {
                      content: TARGET_TIP,
                      delay: 400,
                      progress: true,
                      width: 360,
                    })
                  }
                  onBlur={tip.scheduleHide}
                >
                  目标与正类
                </button>
              </h2>
              <span className="card-note">{context.target.confirmed ? "已确认" : "待确认"}</span>
            </div>

            <label className="field">
              <span>目标变量</span>
              <select
                value={target}
                disabled={busy}
                onChange={(event) => {
                  markDirty();
                  const next = event.target.value;
                  setTarget(next);
                  const candidate = candidates.find((item) => item.column === next);
                  setPositive(candidate ? String(candidate.positive.value) : "");
                }}
              >
                {targetOptions.map((column) => (
                  <option key={column.name} value={column.name}>
                    {column.name}
                  </option>
                ))}
              </select>
            </label>
            <p className="hint">
              {candidates.length
                ? `候选 ${candidates.length} 个二分类列；当前 ${target} 为 ${targetLabels.join(" / ")}。`
                : targetsState.status === "error"
                  ? "候选目标读取失败；仍可先应用当前目标。"
                  : "正在读取候选目标…"}
            </p>

            <label className="field">
              <span>正类</span>
              <select
                value={positive}
                disabled={busy || positiveOptions.length === 0}
                onChange={(event) => {
                  markDirty();
                  setPositive(event.target.value);
                }}
              >
                {positiveOptions.map((item, index) => (
                  <option key={`${String(item.value)}-${index}`} value={String(item.value ?? "")}>
                    {item.label}（{item.n}）
                  </option>
                ))}
              </select>
            </label>
            <p className="hint">
              {selectedCandidate
                ? `映射：${selectedCandidate.positive.label} → 正类，${selectedCandidate.negative.label} → 负类。`
                : sameTarget
                  ? `映射：${context.target.positive_label} → 正类，${context.target.negative_label} → 负类。`
                  : "正类由系统按取值与频数自动判定，应用后可调整。"}
            </p>

            {selectedCandidate && (
              <div className="target-checks">
                <div className="check-line">
                  <span className="check-dot" aria-hidden="true" />
                  恰好二分类 · {targetLabels.join(" / ")}
                  <b>通过</b>
                </div>
                <div className="check-line">
                  <span className="check-dot" aria-hidden="true" />
                  目标缺失 {selectedCandidate.n_missing} 行 · complete-case
                  <b>{selectedCandidate.n_missing ? "已排除" : "无缺失"}</b>
                </div>
                <div className="group-block">
                  <div className="group-head">
                    <span>分析样本</span>
                    <b className="num">
                      {selectedCandidate.positive.n + selectedCandidate.negative.n}
                    </b>
                  </div>
                  <div className="dist-bar">
                    <i style={{ width: `${positiveShare}%` }} />
                  </div>
                  <div className="group-legend">
                    <span>
                      <b className="num">{selectedCandidate.positive.n}</b>{" "}
                      {selectedCandidate.positive.label} · {positiveShare.toFixed(1)}%
                    </span>
                    <span>
                      <b className="num">{selectedCandidate.negative.n}</b>{" "}
                      {selectedCandidate.negative.label} · {(100 - positiveShare).toFixed(1)}%
                    </span>
                  </div>
                </div>
                {missingRate >= 0.4 && (
                  <p className="hint is-error">目标缺失 ≥40%：应用后无法生成正式证据包。</p>
                )}
              </div>
            )}
          </section>
        </div>

        <div className="apply-bar">
          <button className="btn btn-primary" type="button" onClick={handleApply} disabled={busy || !target}>
            {busy ? "正在应用…" : "应用数据口径"}
          </button>

          <div
            className={`apply-progress${busy ? " is-running" : ""}${
              applyState.status === "done" ? " is-done" : ""
            }`}
            aria-hidden="true"
          >
            {APPLY_STEPS.map((label, index) => (
              <Fragment key={label}>
                {index > 0 && (
                  <i className="apply-link" style={{ "--d": `${0.16 + index * 0.3}s` }} />
                )}
                <span className="apply-step" style={{ "--d": `${0.3 + index * 0.3}s` }}>
                  {label}
                </span>
              </Fragment>
            ))}
          </div>

          {applyState.status === "error" && applyState.message && (
            <span className="status-line is-error" role="alert">
              {applyState.message}
            </span>
          )}
          <button
            className="btn btn-secondary"
            type="button"
            disabled={!context.target.confirmed}
            title={context.target.confirmed ? "进入分析意图" : "请先应用数据口径确认目标"}
            onClick={() => navigate("/intent")}
          >
            下一步：选择意图
          </button>
          <button
            className="btn btn-secondary"
            type="button"
            onClick={() => {
              clear();
              navigate("/");
            }}
          >
            重新上传
          </button>
        </div>
        {tip.card}
      </main>
    </>
  );
}
