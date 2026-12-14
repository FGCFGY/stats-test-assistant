import useHoverTip from "./HoverTip.jsx";

const WELCH = {
  title: "Welch t 检验",
  body: "用于比较两组均值差异；不要求两组方差相等，自由度用 Welch–Satterthwaite 近似。",
  more: "方差不齐或样本量不等时优先用它；对中等偏态也较稳健，但两组仍需独立。",
};

const PERMUTATION = {
  title: "置换检验",
  body: "打乱分组标签后重算统计量，得到经验零分布，再据此给出 p 值。",
  more: "不依赖正态假设，B 越大越稳定；代价是计算量随 B 线性增加。",
};

const PEARSON = {
  title: "Pearson r",
  body: "衡量两个变量的线性相关强度，取值 −1 到 1。",
  more: "要求关系近似线性、无明显离群点；否则改用 Spearman 或置换相关。",
};

const SPEARMAN = {
  title: "Spearman ρ",
  body: "先把数值换成秩次再算相关，衡量的是单调关系。",
  more: "抗离群点、不要求线性，适合有序变量或明显偏态的数据。",
};

const PERMUTATION_CORR = {
  title: "置换相关",
  body: "打乱其中一个变量的顺序，用重排后的相关系数构造零分布。",
  more: "用于相关性的经验检验；同样不依赖正态假设，B 为置换次数。",
};

const WILSON = {
  title: "Wilson 区间",
  body: "二项比例的一种置信区间，用得分区间近似构造。",
  more: "小样本和极端比例（接近 0 或 1）下比正态近似更稳，本卡作为正式方法。",
};

const CLOPPER_PEARSON = {
  title: "Clopper-Pearson 区间",
  body: "由二项分布精确反解得到的比例区间。",
  more: "实际覆盖概率不低于名义水平，但偏保守、区间更宽，本卡作为对照方法。",
};

const STUDENT = {
  title: "Student t 检验",
  body: "合并两组方差的经典 t 检验。",
  more: "要求两组方差接近；本期不开放，只作方法对照。",
};

const METHODS = {
  welch: WELCH,
  welch_t: WELCH,
  "Welch t": WELCH,
  "Welch t 检验": WELCH,
  student: STUDENT,
  student_t: STUDENT,
  "Student t": STUDENT,
  permutation: PERMUTATION,
  permutation_test: PERMUTATION,
  置换检验: PERMUTATION,
  pearson: PEARSON,
  pearson_r: PEARSON,
  "Pearson r": PEARSON,
  spearman: SPEARMAN,
  spearman_rho: SPEARMAN,
  "Spearman ρ": SPEARMAN,
  permutation_corr: PERMUTATION_CORR,
  permutation_correlation: PERMUTATION_CORR,
  置换相关: PERMUTATION_CORR,
  wilson: WILSON,
  "Wilson 区间": WILSON,
  "Wilson": WILSON,
  clopper_pearson: CLOPPER_PEARSON,
  clopper_p: CLOPPER_PEARSON,
  "Clopper-Pearson": CLOPPER_PEARSON,
  "Clopper-Pearson 区间": CLOPPER_PEARSON,
};

export function methodInfo(code, label) {
  return METHODS[code] || METHODS[label] || null;
}

export default function MethodName({ code, label, className = "" }) {
  const tip = useHoverTip();
  const info = methodInfo(code, label);
  const text = label ?? code;
  if (!info) return <>{text}</>;

  const content = (
    <>
      <h4 className="hover-tip-title">{info.title}</h4>
      <p className="hover-tip-text">{info.body}</p>
      <p className="hover-tip-text">{info.more}</p>
    </>
  );

  return (
    <span
      className={`method-name${className ? ` ${className}` : ""}`}
      tabIndex={0}
      onMouseEnter={(event) =>
        tip.start(`method-${info.title}`, event.currentTarget, { content, progress: true, width: 340 })
      }
      onMouseLeave={tip.scheduleHide}
      onFocus={(event) =>
        tip.start(`method-${info.title}`, event.currentTarget, { content, progress: true, width: 340 })
      }
      onBlur={tip.scheduleHide}
    >
      {text}
      {tip.card}
    </span>
  );
}
