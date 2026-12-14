import { useEffect, useRef, useState } from "react";

import { fetchHistoryRecord } from "../api/client.js";
import NullDistribution from "./NullDistribution.jsx";
import { CoverageChart, PrecisionChart } from "./ProportionPanel.jsx";

const VERDICT_LABEL = { pass: "满足", warn: "警示", fail: "不满足", info: "参考" };
const VERDICT_CLASS = { pass: "is-ok", warn: "is-warn", fail: "is-fail" };
const CARD_TYPE_LABEL = { test: "检验卡", estimate: "估计卡", check: "检查卡" };
const SEVERITY_LABEL = { low: "低", medium: "中", high: "高" };
const EVIDENCE_LABEL = { evidence: "evidence.json", report: "report.md" };
const DECISION_ALPHA = "0.05";

const SAMPLE_FIELDS = {
  mean_diff_2group: [
    ["n_total_raw", "原始行"],
    ["excluded_duplicates", "去重排除"],
    ["excluded_target_missing", "目标缺失排除"],
    ["excluded_variable_missing_total", "变量缺失排除"],
    ["n_analysis", "分析样本"],
  ],
  corr_two_vars: [
    ["n_total", "总行数"],
    ["excluded_pair_missing", "成对缺失排除"],
    ["n_pairs", "成对样本"],
  ],
  prop_one_group: [
    ["n_total_raw", "原始行"],
    ["excluded_duplicates", "去重排除"],
    ["n_after_a", "A 后"],
    ["missing_total", "缺失 / 哨兵"],
    ["n_analysis", "分析样本"],
  ],
  missing_profile: [
    ["n_total_raw", "原始行"],
    ["excluded_duplicates", "去重排除"],
    ["n_after_a", "A 后"],
    ["n_excluded", "被排除行"],
    ["n_complete", "完整行"],
  ],
};

function formatNum(value, digits = 4) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return String(Number(number.toPrecision(digits)));
}

function formatP(value) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  if (number < 0.001) return "< 0.001";
  return Number(number.toPrecision(4)).toString();
}

function formatPct(value, digits = 2) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return `${(number * 100).toFixed(digits)}%`;
}

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

function formatTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  const pad = (number) => String(number).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
    date.getHours(),
  )}:${pad(date.getMinutes())}`;
}

function decisionLabel(value) {
  if (value === "reject" || value === "拒绝 H0") return "拒绝 H0";
  if (value === "not_reject" || value === "不拒绝 H0") return "不拒绝 H0";
  if (value === "unavailable") return "不可用";
  return value ?? "—";
}

function interval(low, high) {
  if (low === null || low === undefined || high === null || high === undefined) return "—";
  return `[${formatNum(low)}, ${formatNum(high)}]`;
}

function Stats({ items }) {
  const visible = items.filter((item) => item && item[1] !== null && item[1] !== undefined);
  if (!visible.length) return null;
  return (
    <dl className="modal-stats">
      {visible.map(([label, value], index) => (
        <div key={`${label}-${index}`}>
          <dt>{label}</dt>
          <dd className={typeof value === "object" ? undefined : "num"}>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function Section({ title, note, children }) {
  return (
    <section className="modal-section">
      <div className="modal-section-head">
        <h3>{title}</h3>
        {note ? <span>{note}</span> : null}
      </div>
      {children}
    </section>
  );
}

function MeanMain({ record }) {
  const descriptive = record.blocks?.descriptive ?? {};
  const test = record.blocks?.test ?? {};
  const estimate = record.blocks?.estimate ?? {};
  const effects = estimate.effect_sizes ?? record.result?.effect_sizes ?? [];
  const hedges = effects.find((item) => item.name === "hedges_g");
  const auc = effects.find((item) => item.name === "auc");
  const groups = descriptive.groups ?? [];

  return (
    <Section title="主结论" note={record.method?.label ?? test.method}>
      <Stats
        items={[
          ["变量", descriptive.variable],
          [
            "组别",
            groups.length
              ? groups.map((group) => `${group.label}（n=${formatCount(group.n)}）`).join(" vs ")
              : null,
          ],
          ["均值差", formatNum(estimate.estimate)],
          ["95% CI", interval(estimate.ci?.[0], estimate.ci?.[1])],
          ["p 值", formatP(test.p_value)],
          ["判定", decisionLabel(test.decision)],
          ["方向", estimate.direction],
          ["Hedges' g", formatNum(hedges?.value)],
          ["AUC", formatNum(auc?.value)],
          ["分析样本", formatCount(record.sample_flow?.n_analysis)],
        ]}
      />
      {record.method?.why ? <p className="hint">方法理由：{record.method.why}</p> : null}
    </Section>
  );
}

function CorrMain({ record }) {
  const test = record.blocks?.test ?? {};
  const estimate = record.blocks?.estimate ?? {};
  const descriptive = record.blocks?.descriptive ?? {};
  const xName = descriptive.x?.name ?? "x";
  const yName = descriptive.y?.name ?? "y";

  return (
    <Section title="主结论" note={record.method?.label ?? test.method}>
      <Stats
        items={[
          ["变量对", `${xName} × ${yName}`],
          ["相关系数", formatNum(estimate.value)],
          ["95% CI", interval(estimate.ci_low, estimate.ci_high)],
          ["p 值", formatP(test.p_value)],
          ["判定", decisionLabel(test.decision)],
          ["方向 / 强度", [estimate.direction, estimate.strength].filter(Boolean).join(" / ")],
          ["成对样本", formatCount(descriptive.n_pairs)],
        ]}
      />
      {record.method?.why ? <p className="hint">方法理由：{record.method.why}</p> : null}
    </Section>
  );
}

function PropMain({ record }) {
  const result = record.result ?? {};
  const comparison = record.card_extras?.method_comparison?.methods ?? [];

  return (
    <Section title="主结论" note={record.method?.label ?? result.method}>
      <Stats
        items={[
          ["事件列", record.blocks?.descriptive?.column],
          ["事件水平", record.blocks?.descriptive?.event_level_label],
          ["样本比例 p̂", formatPct(result.p_hat)],
          ["Wilson 95% CI", interval(result.ci_wilson?.[0], result.ci_wilson?.[1])],
          ["CP 95% CI", interval(result.ci_clopper_pearson?.[0], result.ci_clopper_pearson?.[1])],
          ["事件 / 非事件", `${formatCount(result.events)} / ${formatCount(result.non_events)}`],
          ["分析样本", formatCount(result.n_analysis)],
        ]}
      />
      {comparison.length ? (
        <table className="type-table">
          <thead>
            <tr>
              <th>方法</th>
              <th>95% CI</th>
              <th>区间宽度</th>
            </tr>
          </thead>
          <tbody>
            {comparison.map((item) => (
              <tr key={item.method}>
                <td>{item.label}</td>
                <td className="num">{interval(item.low, item.high)}</td>
                <td className="num">{formatPct(item.width)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      <p className="hint">估计卡没有 H0，也没有 p 值；本结果不写显著/不显著。</p>
    </Section>
  );
}

function MissingMain({ record }) {
  const result = record.result ?? {};
  const columns = record.blocks?.descriptive?.columns ?? [];

  return (
    <Section title="主结论" note={`检查 ${formatCount(result.n_columns)} 列`}>
      <Stats
        items={[
          ["检查列数", formatCount(result.n_columns)],
          ["A 后行数", formatCount(result.n_after_a)],
          ["完整行", formatCount(result.n_complete)],
          ["被排除行", formatCount(result.n_excluded)],
          ["排除率", formatPct(result.excluded_rate)],
          ["缺失模式数", formatCount(result.n_patterns_total)],
        ]}
      />
      {columns.length ? (
        <div className="table-wrap">
          <table className="type-table">
            <thead>
              <tr>
                <th>列</th>
                <th>类型</th>
                <th>缺失数</th>
                <th>缺失率</th>
                <th>严重度</th>
              </tr>
            </thead>
            <tbody>
              {columns.map((column) => (
                <tr key={column.name}>
                  <td>
                    {column.name}
                    {column.is_target ? <span className="modal-tag">目标</span> : null}
                  </td>
                  <td>{column.type}</td>
                  <td className="num">{formatCount(column.n_missing_total)}</td>
                  <td className="num">{formatPct(column.missing_rate)}</td>
                  <td>{SEVERITY_LABEL[column.severity] ?? column.severity ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </Section>
  );
}

function MeanPanel({ panel }) {
  const methods = panel.run?.methods ?? [];
  const main = methods.find((item) => item.is_main) ?? methods[0];
  if (!main) return <p className="hint">面板快照中没有方法结果。</p>;
  const crit = main.crit?.[DECISION_ALPHA] ?? {};
  const defaultCaliber = panel.options?.default ?? {};
  const caliber = panel.sample?.caliber ?? defaultCaliber;
  const missingLabel =
    panel.options?.missing?.find((option) => option.value === caliber.missing)?.label ??
    caliber.missing;
  const outlierLabel =
    panel.options?.outlier?.find((option) => option.value === caliber.outlier)?.label ??
    caliber.outlier;

  return (
    <>
      <p className="hint">
        快照口径：缺失 {missingLabel} · 离群 {outlierLabel} · 面板样本 n=
        {formatCount(panel.sample?.n_after)}
      </p>
      <table className="type-table">
        <thead>
          <tr>
            <th>方法</th>
            <th>p 值</th>
            <th>估计</th>
            <th>α=0.05 判定</th>
          </tr>
        </thead>
        <tbody>
          {methods.map((method) => (
            <tr key={method.method_id}>
              <td>
                {method.label}
                {method.is_main ? <span className="modal-tag">主方法</span> : null}
              </td>
              <td className="num">{formatP(method.p_value)}</td>
              <td className="num">{formatNum(method.estimate)}</td>
              <td>
                {method.p_value === null || method.p_value === undefined
                  ? "—"
                  : Number(method.p_value) < 0.05
                    ? "拒绝 H0"
                    : "不拒绝 H0"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="modal-chart">
        <NullDistribution
          values={main.null_values}
          curve={main.null_curve}
          observed={main.estimate}
          label={main.label}
          criticalLow={crit.low ?? null}
          criticalHigh={crit.high ?? null}
        />
      </div>
      {panel.run?.summary ? <p className="hint">{panel.run.summary}</p> : null}
      {panel.flip_matrix?.summary ? <p className="hint">{panel.flip_matrix.summary}</p> : null}
    </>
  );
}

function CorrPanel({ panel }) {
  const rows = panel.rows ?? [];
  if (!rows.length) return <p className="hint">面板快照中没有方法结果。</p>;
  const chartRow =
    rows.find((row) => row.null_values?.length) ??
    rows.find((row) => row.null_curve?.x?.length > 1) ??
    rows[0];
  const tCritical = chartRow.t_crit?.[DECISION_ALPHA];
  const rCritical = chartRow.r_crit?.[DECISION_ALPHA];
  const criticalLow =
    chartRow.method === "permutation_corr" && rCritical !== undefined ? -rCritical : -(tCritical ?? NaN);
  const criticalHigh =
    chartRow.method === "permutation_corr" && rCritical !== undefined ? rCritical : tCritical ?? NaN;

  return (
    <>
      <p className="hint">离群口径 {panel.caliber?.x_outlier ?? "keep"} / {panel.caliber?.y_outlier ?? "keep"} · 成对样本 n={formatCount(panel.n_main)}</p>
      <table className="type-table">
        <thead>
          <tr>
            <th>方法</th>
            <th>估计</th>
            <th>p 值</th>
            <th>α=0.05 判定</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.method}>
              <td>{row.label}</td>
              <td className="num">{formatNum(row.estimate)}</td>
              <td className="num">{formatP(row.p_value)}</td>
              <td>{decisionLabel(row.decision?.[DECISION_ALPHA])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="modal-chart">
        <NullDistribution
          values={chartRow.null_values}
          curve={chartRow.null_curve}
          observed={chartRow.statistic ?? chartRow.estimate}
          label={chartRow.label}
          criticalLow={Number.isFinite(criticalLow) ? criticalLow : null}
          criticalHigh={Number.isFinite(criticalHigh) ? criticalHigh : null}
        />
      </div>
      <p className="hint">{panel.note}</p>
    </>
  );
}

function PropPanel({ panel }) {
  const precision = panel.precision;
  const coverage = panel.coverage;
  const points = precision?.points ?? [];
  const current = points.length
    ? points.reduce((best, item) =>
        Math.abs(item.n - precision.current_n) < Math.abs(best.n - precision.current_n)
          ? item
          : best,
      )
    : null;

  return (
    <>
      <h4 className="modal-subtitle">精度曲线快照</h4>
      <PrecisionChart data={precision} hypothetical={current} />
      <p className="hint">
        本次 n={formatCount(precision?.current_n)} · 半宽≈{formatPct(precision?.current_half_width)}；
        曲线假设 p̂ 固定，不重新抽样。
      </p>

      <h4 className="modal-subtitle">覆盖模拟快照</h4>
      {coverage ? (
        <>
          <Stats
            items={[
              ["覆盖真 p", formatCount(coverage.covered)],
              ["未覆盖", formatCount(coverage.missed)],
              ["长期覆盖率", formatPct(coverage.coverage_rate)],
              ["真 p", formatPct(coverage.true_p)],
              ["模拟 n", formatCount(coverage.sim_n)],
              ["seed", coverage.seed],
            ]}
          />
          <div className="modal-chart">
            <CoverageChart data={coverage} />
          </div>
          <p className="hint">原理演示快照，不是本次数据的置信区间。</p>
        </>
      ) : (
        <p className="hint">该记录未保存覆盖模拟快照。</p>
      )}
    </>
  );
}

function PanelSnapshot({ record }) {
  const panel = record.panel_snapshot;
  if (!panel) {
    return (
      <Section title="稳健性面板快照">
        <p className="hint">
          {record.card_id === "missing_profile"
            ? "检查卡没有稳健性面板。"
            : record.panel_error ?? "该记录未保存面板快照。"}
        </p>
      </Section>
    );
  }
  return (
    <Section title="稳健性面板快照" note="只读 · 不重算">
      {record.card_id === "mean_diff_2group" && <MeanPanel panel={panel} />}
      {record.card_id === "corr_two_vars" && <CorrPanel panel={panel} />}
      {record.card_id === "prop_one_group" && <PropPanel panel={panel} />}
    </Section>
  );
}

function SampleFlow({ record }) {
  const fields = SAMPLE_FIELDS[record.card_id] ?? [];
  const flow = record.sample_flow ?? {};
  const items = fields
    .filter(([key]) => flow[key] !== null && flow[key] !== undefined)
    .map(([key, label]) => [label, formatCount(flow[key])]);
  if (!items.length) return null;
  return (
    <Section title="样本流">
      <Stats items={items} />
    </Section>
  );
}

function Preconditions({ record }) {
  const preconditions = record.blocks?.preconditions ?? [];
  if (!preconditions.length) return null;
  return (
    <Section title="前提检查" note={`${preconditions.length} 条`}>
      <div className="table-wrap">
        <table className="type-table">
          <thead>
            <tr>
              <th>前提</th>
              <th>判定</th>
              <th>处理</th>
              <th>阈值</th>
            </tr>
          </thead>
          <tbody>
            {preconditions.map((item) => (
              <tr key={item.id}>
                <td>{item.name}</td>
                <td>
                  <span className={`chip ${VERDICT_CLASS[item.verdict] ?? ""}`}>
                    {VERDICT_LABEL[item.verdict] ?? item.verdict}
                  </span>
                </td>
                <td>{item.handling}</td>
                <td className="type-source">{item.threshold}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

function Boundary({ record }) {
  const boundary = record.blocks?.boundary ?? [];
  if (!boundary.length) return null;
  return (
    <Section title="结论边界">
      <ul className="boundary-list">
        {boundary.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </Section>
  );
}

function Evidence({ record }) {
  const evidence = record.evidence ?? {};
  return (
    <Section title="证据状态">
      {evidence.available ? (
        <>
          <div className="modal-chips">
            {(evidence.files ?? []).map((kind) => (
              <span className="chip is-ok" key={kind}>
                {EVIDENCE_LABEL[kind] ?? kind}
              </span>
            ))}
          </div>
          <p className="hint">
            该次结果生成过正式证据包。历史详情暂不提供下载，证据文件仍保留在
            output/api_runs 下。
          </p>
        </>
      ) : (
        <p className="hint">该记录没有正式证据包。</p>
      )}
    </Section>
  );
}

export default function HistoryDetail({ recordId, onClose }) {
  const [state, setState] = useState({ status: "loading", record: null, message: "" });
  const [attempt, setAttempt] = useState(0);
  const closeRef = useRef(null);

  useEffect(() => {
    let alive = true;
    setState({ status: "loading", record: null, message: "" });
    fetchHistoryRecord(recordId)
      .then((record) => {
        if (alive) setState({ status: "ready", record, message: "" });
      })
      .catch((error) => {
        if (alive) setState({ status: "error", record: null, message: error.message });
      });
    return () => {
      alive = false;
    };
  }, [recordId, attempt]);

  useEffect(() => {
    closeRef.current?.focus();
    function handleKeyDown(event) {
      if (event.key === "Escape") onClose();
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  const record = state.record;

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div
        className="history-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="history-detail-title"
        onClick={(event) => event.stopPropagation()}
      >
        <header className="modal-head">
          <div className="modal-head-main">
            <p className="kicker">History record</p>
            <h2 id="history-detail-title">{record?.title ?? "历史检验记录"}</h2>
            <p className="modal-meta">
              {record ? (
                <>
                  <span>{record.dataset?.label ?? "未命名数据"}</span>
                  <span>{formatTime(record.created_at)}</span>
                  <span>
                    {record.card_id} · {record.card_version}
                  </span>
                  <span>{CARD_TYPE_LABEL[record.card_type] ?? record.card_type}</span>
                </>
              ) : (
                "正在读取记录…"
              )}
            </p>
          </div>
          <div className="modal-head-actions">
            {record ? <span className="badge badge-ok">{record.status}</span> : null}
            <button
              ref={closeRef}
              className="drawer-close"
              type="button"
              aria-label="关闭历史详情"
              onClick={onClose}
            >
              ×
            </button>
          </div>
        </header>

        <div className="modal-body">
          {state.status === "loading" && (
            <div className="drawer-status" role="status">
              <b>正在读取历史详情…</b>
              <span>只读取已保存的记录，不重新计算。</span>
            </div>
          )}

          {state.status === "error" && (
            <div className="drawer-status is-error" role="alert">
              <b>历史详情读取失败</b>
              <span>{state.message}</span>
              <button
                className="btn btn-secondary"
                type="button"
                onClick={() => setAttempt((value) => value + 1)}
              >
                重试
              </button>
            </div>
          )}

          {state.status === "ready" && record && (
            <>
              <section className="modal-section modal-lead">
                <p className="modal-question">{record.question}</p>
                <p className="modal-headline">{record.headline}</p>
              </section>

              {record.card_id === "mean_diff_2group" && <MeanMain record={record} />}
              {record.card_id === "corr_two_vars" && <CorrMain record={record} />}
              {record.card_id === "prop_one_group" && <PropMain record={record} />}
              {record.card_id === "missing_profile" && <MissingMain record={record} />}

              <PanelSnapshot record={record} />
              <SampleFlow record={record} />
              <Preconditions record={record} />
              <Boundary record={record} />
              <Evidence record={record} />
            </>
          )}
        </div>

        <footer className="modal-foot">只读历史记录 · 不重新计算 · 不修改证据</footer>
      </div>
    </div>
  );
}
