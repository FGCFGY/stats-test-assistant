import { Link } from "react-router-dom";

import useHoverTip from "./HoverTip.jsx";

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

const DATA_TIP = (
  <>
    <h4 className="hover-tip-title">调整数据与口径</h4>
    <p className="hover-tip-text">将回到上一个页面，修改本次分析的基本数据口径。</p>
  </>
);

export default function ASummaryCard({ context }) {
  const target = context.target;
  const analysis = target.n_positive + target.n_negative;
  const tip = useHoverTip();
  return (
    <aside className="a-card">
      <p className="kicker">CURRENT DATASET · A</p>
      <h2 className="a-file">{context.file.name}</h2>
      <p className="a-meta">
        {formatCount(context.file.n_total)} 行 × {context.file.n_columns} 列
      </p>
      <p className={target.confirmed ? "a-status is-ok" : "a-status is-warn"}>
        {target.confirmed ? "项目级口径已确认" : "项目级口径待确认"}
      </p>
      <dl className="a-facts">
        <div>
          <dt>目标列</dt>
          <dd>{target.column}</dd>
        </div>
        <div>
          <dt>正类</dt>
          <dd>{target.positive_label}</dd>
        </div>
        <div>
          <dt>分析样本</dt>
          <dd className="num">{formatCount(analysis)}</dd>
        </div>
        <div>
          <dt>分组</dt>
          <dd className="num">
            {formatCount(target.n_positive)} / {formatCount(target.n_negative)}
          </dd>
        </div>
      </dl>
      <Link
        className="side-btn"
        to="/data"
        onMouseEnter={(event) => tip.start("a-data", event.currentTarget, { content: DATA_TIP })}
        onMouseLeave={tip.scheduleHide}
        onFocus={(event) => tip.start("a-data", event.currentTarget, { content: DATA_TIP })}
        onBlur={tip.scheduleHide}
      >
        调整数据与口径
      </Link>
      {tip.card}
    </aside>
  );
}
