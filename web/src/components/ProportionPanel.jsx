import { useEffect, useState } from "react";

import { fetchPanel } from "../api/client.js";

const PRECISION_EXPLAIN = {
  question: "样本量增加，区间会窄多少？为什么小样本的区间这么宽？",
  bullets: [
    ["曲线", "在 p̂ 固定为本次观测值的假设下，Wilson 95% CI 半宽随 n 的变化。"],
    ["深色标记", "本次样本的 n 与半宽；它告诉你当前估计的精度。"],
    ["橙色标记", "你拖动的「假设 n」，只用于理解精度变化。"],
  ],
  boundary:
    "这是假设情景，不是重新抽样，也不是对总体做预测。区间窄只代表抽样精度高，不代表没有选择偏差。",
};

const COVERAGE_EXPLAIN = {
  question: "「95% 置信区间」里的 95%，到底在数什么？",
  bullets: [
    ["固定真 p", "重复抽样 100 次，每次算一个 Wilson 95% CI。"],
    ["绿色", "区间覆盖了真 p。"],
    ["红色", "区间没有覆盖真 p；单次不覆盖是正常现象。"],
    ["长期看", "约 95% 的区间会覆盖真 p；这是覆盖率的含义。"],
  ],
  boundary:
    "这是教学模拟，不是本次数据的置信区间，也不能用来推断当前样本的总体。它的作用只是解释「覆盖率」这个概念。",
};

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

function formatPct(value, digits = 1) {
  if (value === null || value === undefined) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

function Explanation({ data }) {
  return (
    <aside className="prop-panel-explain">
      <h3>这张图回答什么</h3>
      <p>{data.question}</p>
      <h4>怎么看</h4>
      <ul>
        {data.bullets.map(([label, text]) => (
          <li key={label}>
            <b>{label}</b>：{text}
          </li>
        ))}
      </ul>
      <div className="prop-panel-boundary">
        <b>边界：</b>
        {data.boundary}
      </div>
    </aside>
  );
}

export function PrecisionChart({ data, hypothetical }) {
  if (!data?.points?.length) {
    return <p className="hint">精度曲线暂不可用。</p>;
  }
  const W = 660;
  const H = 280;
  const L = 58;
  const R = 22;
  const T = 20;
  const B = 44;
  const plotW = W - L - R;
  const plotH = H - T - B;
  const points = data.points;
  const minN = points[0].n;
  const maxN = points[points.length - 1].n;
  const maxHalf = Math.max(...points.map((item) => item.half_width), 0.0001);
  const x = (n) =>
    L +
    ((Math.log(n) - Math.log(minN)) / (Math.log(maxN) - Math.log(minN) || 1)) *
      plotW;
  const y = (half) => T + plotH - (half / maxHalf) * plotH;
  const path = points
    .map(
      (item, index) =>
        `${index === 0 ? "M" : "L"}${x(item.n).toFixed(2)} ${y(item.half_width).toFixed(2)}`,
    )
    .join(" ");
  const ticks = [minN, 30, 100, 300, 1000, 3000, 10000, maxN]
    .filter((value, index, array) => value >= minN && value <= maxN && array.indexOf(value) === index)
    .sort((a, b) => a - b);
  const current = points.reduce((best, item) =>
    Math.abs(item.n - data.current_n) < Math.abs(best.n - data.current_n)
      ? item
      : best,
  );
  const hyp = hypothetical ?? points[0];

  return (
    <svg className="prop-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="样本量与区间半宽">
      {[0, 0.25, 0.5, 0.75, 1].map((ratio) => {
        const yy = T + plotH - ratio * plotH;
        return (
          <g key={ratio}>
            <line x1={L} y1={yy} x2={W - R} y2={yy} stroke="#eef2f7" />
            <text x={L - 8} y={yy + 4} textAnchor="end" fontSize="10" fill="#5f7085">
              {formatPct(maxHalf * ratio)}
            </text>
          </g>
        );
      })}
      {ticks.map((n) => (
        <g key={n}>
          <line x1={x(n)} y1={T} x2={x(n)} y2={T + plotH} stroke="#f4f7fa" />
          <text x={x(n)} y={T + plotH + 18} textAnchor="middle" fontSize="10" fill="#5f7085">
            {formatCount(n)}
          </text>
        </g>
      ))}
      <path d={path} fill="none" stroke="#0f766e" strokeWidth="2.4" />
      <line
        x1={x(current.n)}
        y1={T}
        x2={x(current.n)}
        y2={T + plotH}
        stroke="#123a5c"
        strokeDasharray="4 4"
        opacity="0.5"
      />
      <circle cx={x(current.n)} cy={y(current.half_width)} r="4.5" fill="#123a5c" />
      <text
        x={Math.min(x(current.n) + 8, W - R - 130)}
        y={Math.max(y(current.half_width) - 10, T + 14)}
        fontSize="10"
        fill="#123a5c"
      >
        当前 n={formatCount(current.n)} · 半宽 {formatPct(current.half_width)}
      </text>
      <circle cx={x(hyp.n)} cy={y(hyp.half_width)} r="4.5" fill="#b45309" />
      <text
        x={Math.min(x(hyp.n) + 8, W - R - 130)}
        y={Math.min(y(hyp.half_width) + 16, T + plotH - 4)}
        fontSize="10"
        fill="#b45309"
      >
        假设 n={formatCount(hyp.n)} · 半宽 {formatPct(hyp.half_width)}
      </text>
      <text x={L + plotW / 2} y={H - 6} textAnchor="middle" fontSize="10" fill="#5f7085">
        分析样本量 n（对数轴）
      </text>
    </svg>
  );
}

export function CoverageChart({ data }) {
  if (!data?.intervals?.length) {
    return <p className="hint">覆盖模拟暂不可用。</p>;
  }
  const W = 660;
  const H = 360;
  const L = 50;
  const R = 20;
  const T = 42;
  const B = 38;
  const plotW = W - L - R;
  const plotH = H - T - B;
  const x = (value) => L + value * plotW;
  const rows = data.intervals.length;
  const rowH = plotH / rows;
  return (
    <svg className="prop-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="覆盖模拟">
      <rect x={L} y={T} width={plotW} height={plotH} fill="#fbfcfe" stroke="#e2e8f0" rx="5" />
      <line
        x1={x(data.true_p)}
        y1={T}
        x2={x(data.true_p)}
        y2={T + plotH}
        stroke="#b45309"
        strokeDasharray="5 4"
      />
      <text x={x(data.true_p) + 5} y={T - 10} fontSize="10" fill="#b45309">
        真 p={formatPct(data.true_p)}
      </text>
      {data.intervals.map((item, index) => {
        const yy = T + index * rowH + rowH / 2;
        return (
          <line
            key={index}
            x1={x(item.low)}
            y1={yy}
            x2={x(item.high)}
            y2={yy}
            stroke={item.cover ? "#15803d" : "#b42318"}
            strokeWidth="2"
            opacity={item.cover ? 0.72 : 0.95}
          />
        );
      })}
      {[0, 0.25, 0.5, 0.75, 1].map((value) => (
        <g key={value}>
          <line x1={x(value)} y1={T + plotH} x2={x(value)} y2={T + plotH + 4} stroke="#cbd5e1" />
          <text
            x={x(value)}
            y={T + plotH + 17}
            textAnchor="middle"
            fontSize="10"
            fill="#5f7085"
          >
            {formatPct(value, 0)}
          </text>
        </g>
      ))}
      <g>
        <line x1={L + 8} y1={T + 12} x2={L + 28} y2={T + 12} stroke="#15803d" strokeWidth="2.5" />
        <text x={L + 34} y={T + 16} fontSize="10" fill="#5f7085">覆盖真 p</text>
        <line x1={L + 120} y1={T + 12} x2={L + 140} y2={T + 12} stroke="#b42318" strokeWidth="2.5" />
        <text x={L + 146} y={T + 16} fontSize="10" fill="#5f7085">未覆盖</text>
      </g>
      <text x={L + plotW / 2} y={H - 6} textAnchor="middle" fontSize="10" fill="#5f7085">
        比例 p 的 95% CI
      </text>
    </svg>
  );
}

export default function ProportionPanel({ sessionId, pHat }) {
  const [precision, setPrecision] = useState(null);
  const [coverage, setCoverage] = useState(null);
  const [hypoIndex, setHypoIndex] = useState(0);
  const [trueP, setTrueP] = useState(
    Math.min(99.9, Math.max(0.1, Math.round((pHat ?? 0.5) * 1000) / 10)),
  );
  const [simN, setSimN] = useState(100);
  const [seed, setSeed] = useState(42);
  const [precisionLoading, setPrecisionLoading] = useState(false);
  const [coverageLoading, setCoverageLoading] = useState(false);
  const [precisionError, setPrecisionError] = useState("");
  const [coverageError, setCoverageError] = useState("");

  useEffect(() => {
    setPrecisionLoading(true);
    fetchPanel(sessionId, { mode: "precision" })
      .then((data) => {
        setPrecision(data);
        setHypoIndex(0);
        setPrecisionError("");
      })
      .catch((err) => setPrecisionError(err.message))
      .finally(() => setPrecisionLoading(false));
  }, [sessionId]);

  async function runCoverage(nextSeed = seed) {
    setCoverageLoading(true);
    setSeed(nextSeed);
    try {
      const data = await fetchPanel(sessionId, {
        mode: "coverage",
        true_p: trueP / 100,
        sim_n: simN,
        seed: nextSeed,
      });
      setCoverage(data);
      setTrueP(Number((data.true_p * 100).toFixed(1)));
      setCoverageError("");
    } catch (err) {
      setCoverageError(err.message);
    } finally {
      setCoverageLoading(false);
    }
  }

  useEffect(() => {
    runCoverage(seed);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  const hypothetical = precision?.points?.[hypoIndex] ?? null;

  return (
    <>
      <section className="prop-panel-block">
        <div className="prop-panel-main">
          <div className="prop-panel-head">
            <p className="kicker">04 / 可信支撑</p>
            <h3>精度曲线：n 与区间宽度</h3>
            <p className="card-sub">拖动滑轨，看「假设样本量变化」时 95% CI 半宽会怎么变。</p>
          </div>
          {precisionError && (
            <div className="load-status is-error" role="alert">
              <b>精度曲线读取失败</b>
              <span>{precisionError}</span>
            </div>
          )}
          {precisionLoading && !precision ? (
            <p className="hint">正在读取精度曲线…</p>
          ) : (
            <PrecisionChart data={precision} hypothetical={hypothetical} />
          )}
          {precision && (
            <div className="prop-controls">
              <label className="prop-control-row">
                <span>假设样本量</span>
                <input
                  type="range"
                  min="0"
                  max={precision.points.length - 1}
                  step="1"
                  value={hypoIndex}
                  onChange={(event) => setHypoIndex(Number(event.target.value))}
                />
                <b className="num">n≈{formatCount(hypothetical?.n)}</b>
              </label>
              <div className="prop-control-row">
                <span>假设 p̂ 固定</span>
                <span className="hint">{formatPct(precision.p_hat)} 不变，只看精度变化。</span>
                <b className="num">半宽≈{formatPct(hypothetical?.half_width)}</b>
              </div>
            </div>
          )}
          <span className="prop-pill">n 翻 4 倍，半宽大约减半；但窄不等于无偏。</span>
        </div>
        <Explanation data={PRECISION_EXPLAIN} />
      </section>

      <section className="prop-panel-block">
        <div className="prop-panel-main">
          <div className="prop-panel-head">
            <p className="kicker">05 / 原理演示</p>
            <h3>覆盖模拟：95% CI 到底什么意思</h3>
            <p className="card-sub">
              每条横线是一次模拟抽样得到的 95% CI；看有多少条覆盖了真 p。
            </p>
          </div>
          {coverageError && (
            <div className="load-status is-error" role="alert">
              <b>覆盖模拟失败</b>
              <span>{coverageError}</span>
            </div>
          )}
          <div className="prop-controls">
            <label className="prop-control-row">
              <span>假设真 p</span>
              <input
                type="range"
                min="0.1"
                max="99.9"
                step="0.1"
                value={trueP}
                onChange={(event) => setTrueP(Number(event.target.value))}
              />
              <b className="num">{trueP.toFixed(1)}%</b>
            </label>
            <label className="prop-control-row">
              <span>每次抽样 n</span>
              <input
                type="range"
                min="10"
                max="500"
                step="10"
                value={simN}
                onChange={(event) => setSimN(Number(event.target.value))}
              />
              <b className="num">{simN}</b>
            </label>
            <div className="prop-control-row">
              <span>模拟</span>
              <div className="prop-actions">
                <button
                  className="btn btn-primary"
                  type="button"
                  disabled={coverageLoading}
                  onClick={() => runCoverage(seed)}
                >
                  {coverageLoading ? "正在模拟…" : "运行模拟"}
                </button>
                <button
                  className="btn btn-secondary"
                  type="button"
                  disabled={coverageLoading}
                  onClick={() => runCoverage(seed + 1)}
                >
                  重新抽样
                </button>
              </div>
            </div>
            <p className="hint">
              参数改变后点「运行模拟」才重新计算；「重新抽样」会换一组随机样本。seed={seed}；100 次覆盖率有噪声。
            </p>
          </div>
          {coverage && (
            <div className="prop-stats">
              <div>
                覆盖真 p<b className="num">{coverage.covered}</b>
              </div>
              <div>
                未覆盖<b className="num">{coverage.missed}</b>
              </div>
              <div>
                长期覆盖率<b className="num">{formatPct(coverage.coverage_rate)}</b>
              </div>
              <div>
                模拟 n<b className="num">{coverage.sim_n}</b>
              </div>
            </div>
          )}
          <CoverageChart data={coverage} />
          <span className="prop-pill">原理演示，不是本次数据结果，不进入证据包。</span>
        </div>
        <Explanation data={COVERAGE_EXPLAIN} />
      </section>
    </>
  );
}
