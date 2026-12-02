function formatNum(value, digits = 4) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return String(Number(number.toPrecision(digits)));
}

/**
 * 两张卡共用的零分布图：同一套坐标、拒绝域、观测线与标注样式。
 * curve 用于理论分布，values 用于模拟零分布；二者只需给一个。
 */
export default function NullDistribution({
  values,
  curve,
  observed,
  label,
  criticalLow,
  criticalHigh,
  hint,
}) {
  const hasCurve = Boolean(curve?.x?.length > 1 && curve?.y?.length === curve.x.length);
  const hasValues = Boolean(values?.length);
  if (!hasCurve && !hasValues) {
    return <p className="hint">该方法没有可用的零分布样本。</p>;
  }
  const width = 560;
  const height = 220;
  const padding = 26;
  const xs = hasCurve ? curve.x : values;
  const all = [...xs];
  if (observed !== null && observed !== undefined) all.push(observed);
  if (criticalLow !== null && criticalLow !== undefined) all.push(criticalLow);
  if (criticalHigh !== null && criticalHigh !== undefined) all.push(criticalHigh);
  const min = Math.min(...all);
  const max = Math.max(...all);
  const span = max - min || 1;
  const toX = (value) => padding + ((value - min) / span) * (width - padding * 2);
  const baseY = height - padding;
  const observedX =
    observed === null || observed === undefined ? null : toX(observed);
  const lowX =
    criticalLow === null || criticalLow === undefined
      ? null
      : Math.max(padding, Math.min(width - padding, toX(criticalLow)));
  const highX =
    criticalHigh === null || criticalHigh === undefined
      ? null
      : Math.max(padding, Math.min(width - padding, toX(criticalHigh)));

  let curvePoints = "";
  let curveArea = "";
  let bars = [];
  if (hasCurve) {
    const peak = Math.max(...curve.y) || 1;
    const points = curve.x.map((x, index) => [
      toX(x),
      baseY - (curve.y[index] / peak) * (height - padding * 2),
    ]);
    curvePoints = points.map(([x, y]) => `${x},${y}`).join(" ");
    curveArea =
      `M ${points[0][0]},${baseY} ` +
      points.map(([x, y]) => `L ${x},${y}`).join(" ") +
      ` L ${points[points.length - 1][0]},${baseY} Z`;
  } else {
    const bins = 28;
    const counts = new Array(bins).fill(0);
    for (const value of values) {
      const index = Math.min(bins - 1, Math.max(0, Math.floor(((value - min) / span) * bins)));
      counts[index] += 1;
    }
    const peak = Math.max(...counts) || 1;
    const barWidth = (width - padding * 2) / bins;
    bars = counts.map((count, index) => {
      const barHeight = ((height - padding * 2) * count) / peak;
      return (
        <rect
          key={index}
          x={padding + index * barWidth + 1}
          y={baseY - barHeight}
          width={Math.max(1, barWidth - 2)}
          height={barHeight}
          className="chart-bar"
        />
      );
    });
  }

  return (
    <div className="null-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${label} 的 H0 零分布`}>
        <line x1={padding} y1={baseY} x2={width - padding} y2={baseY} className="chart-axis" />
        {lowX !== null && (
          <rect
            x={padding}
            y={padding}
            width={Math.max(0, lowX - padding)}
            height={height - padding * 2}
            className="chart-reject"
          />
        )}
        {highX !== null && (
          <rect
            x={highX}
            y={padding}
            width={Math.max(0, width - padding - highX)}
            height={height - padding * 2}
            className="chart-reject"
          />
        )}
        {hasCurve ? (
          <>
            <path d={curveArea} className="chart-area" />
            <polyline points={curvePoints} className="chart-curve" />
          </>
        ) : (
          bars
        )}
        {observedX !== null && (
          <>
            <line
              x1={observedX}
              y1={padding}
              x2={observedX}
              y2={baseY}
              className="chart-observed"
            />
            <text x={observedX + 6} y={padding + 12} className="chart-note">
              观测值 {formatNum(observed, 5)}
            </text>
          </>
        )}
        <text x={padding} y={height - 8} className="chart-note">
          {formatNum(min, 5)}
        </text>
        <text x={width - padding} y={height - 8} className="chart-note" textAnchor="end">
          {formatNum(max, 5)}
        </text>
      </svg>
      <p className="hint">
        {hint ??
          (hasCurve
            ? "曲线为 H0 下的理论 t 零分布；红色虚线为观测估计；淡红区域为当前 α 的双侧拒绝域。"
            : "灰色柱为 H0 下的模拟零分布；红色虚线为观测估计；淡红区域为当前 α 的双侧拒绝域。")}
      </p>
    </div>
  );
}
