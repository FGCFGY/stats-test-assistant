import { Link } from "react-router-dom";

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

export default function ASummaryCard({ context }) {
  const target = context.target;
  const analysis = target.n_positive + target.n_negative;
  return (
    <aside className="a-card">
      <p className="kicker">CURRENT DATASET · A</p>
      <h2 className="a-file">{context.file.name}</h2>
      <p className="a-meta">
        {formatCount(context.file.n_total)} 行 × {context.file.n_columns} 列 · A_i{" "}
        <span className="num">{context.dataset_instance_short}</span>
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
      <Link className="side-btn" to="/data">
        调整数据与口径
      </Link>
      <p className="a-note">
        这里只报告当前 A 配置；变量选择不属于 A，改变量不会生成新的 A_i。
      </p>
    </aside>
  );
}
