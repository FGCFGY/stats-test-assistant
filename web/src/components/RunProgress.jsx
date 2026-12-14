import { useEffect, useState } from "react";

export default function RunProgress({
  job = null,
  title = "正在计算…",
  hint = "置换检验需要多次重采样，通常会比 t 检验慢；进度按已完成的次数实时更新。",
}) {
  const [estimate, setEstimate] = useState(5);
  const hasReal = job && typeof job.percent === "number";

  useEffect(() => {
    if (hasReal) return undefined;
    const timer = window.setInterval(() => {
      setEstimate((value) => {
        if (value >= 94) return 94;
        const step = Math.max(0.8, (94 - value) * 0.045);
        return Math.min(94, value + step);
      });
    }, 320);
    return () => window.clearInterval(timer);
  }, [hasReal]);

  const progress = hasReal ? job.percent : estimate;
  const shown = Math.round(progress);
  const phase = hasReal && job.stage_label ? job.stage_label : "";
  const counts =
    hasReal && job.total ? `（${job.done} / ${job.total}）` : "";

  return (
    <div
      className="run-progress"
      role="progressbar"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={shown}
      aria-label={title}
    >
      <div className="run-progress-head">
        <b>{title}</b>
        <span className="num">{shown}%</span>
      </div>
      <div className="run-progress-track">
        <i style={{ width: `${progress}%` }} />
      </div>
      <p className="run-progress-hint">
        {phase ? `${phase}${counts}；` : ""}
        {hint}
      </p>
    </div>
  );
}
