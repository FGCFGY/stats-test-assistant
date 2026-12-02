const WIDTH = 360;

function tick(value) {
  if (!Number.isFinite(value)) return "—";
  return String(Number(value.toPrecision(3)));
}

export default function ScatterPlot({ data, height = 220 }) {
  if (!data || !data.points || data.points.length === 0) {
    return <p className="hint">当前两列没有可成对使用的样本，无法绘制散点。</p>;
  }

  const margin = { left: 40, right: 12, top: 12, bottom: 26 };
  const xs = data.points.map((point) => point[0]);
  const ys = data.points.map((point) => point[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const innerW = WIDTH - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  const px = (value) => margin.left + ((value - minX) / spanX) * innerW;
  const py = (value) => margin.top + innerH - ((value - minY) / spanY) * innerH;

  return (
    <svg
      className="scatter-svg"
      viewBox={`0 0 ${WIDTH} ${height}`}
      role="img"
      aria-label={`${data.x} 与 ${data.y} 的散点图`}
    >
      <line
        x1={margin.left}
        y1={margin.top + innerH}
        x2={WIDTH - margin.right}
        y2={margin.top + innerH}
        className="scatter-axis"
      />
      <line
        x1={margin.left}
        y1={margin.top}
        x2={margin.left}
        y2={margin.top + innerH}
        className="scatter-axis"
      />
      {data.points.map((point, index) => (
        <circle key={index} cx={px(point[0])} cy={py(point[1])} r="1.8" className="scatter-dot" />
      ))}
      <text x={margin.left} y={height - 8} className="scatter-tick">
        {tick(minX)}
      </text>
      <text x={WIDTH - margin.right} y={height - 8} textAnchor="end" className="scatter-tick">
        {tick(maxX)}
      </text>
      <text x={margin.left - 6} y={margin.top + innerH} textAnchor="end" className="scatter-tick">
        {tick(minY)}
      </text>
      <text x={margin.left - 6} y={margin.top + 8} textAnchor="end" className="scatter-tick">
        {tick(maxY)}
      </text>
      <text x={margin.left + innerW / 2} y={height - 8} textAnchor="middle" className="scatter-label">
        {data.x}
      </text>
      <text
        x={12}
        y={margin.top + innerH / 2}
        textAnchor="middle"
        transform={`rotate(-90 12 ${margin.top + innerH / 2})`}
        className="scatter-label"
      >
        {data.y}
      </text>
    </svg>
  );
}
