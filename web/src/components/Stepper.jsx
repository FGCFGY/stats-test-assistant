import { Fragment } from "react";

const STEPS = ["01 数据与口径", "02 分析意图", "03 变量与方案", "04 结果"];

export default function Stepper({ active }) {
  return (
    <div className="stepper" aria-label="分析流程">
      {STEPS.map((label, index) => (
        <Fragment key={label}>
          {index > 0 && <span className="step-line" aria-hidden="true" />}
          <span
            className={index === active ? "step is-active" : "step"}
            aria-current={index === active ? "step" : undefined}
          >
            {label}
          </span>
        </Fragment>
      ))}
    </div>
  );
}
