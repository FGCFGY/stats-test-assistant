import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

const CARD_WIDTH = 560;

const EXPLANATIONS = {
  "04": {
    kicker: "讲解 · 04 结论",
    title: (
      <>
        为什么结论不只是“<span className="kw">显著</span>”？
      </>
    ),
    items: [
      <>
        <b>
          <span className="kw">p 值</span>只回答一件事
        </b>
        ：如果两组真的没差异，看到当前结果的概率有多大。
      </>,
      <>
        <b>
          <span className="kw">显著</span>不等于效应大
        </b>
        ：样本越大越容易显著；显著也不等于结论有用。
      </>,
      <>
        <b>所以还要看</b>：<span className="kw">效应量</span>、
        <span className="kw">置信区间</span>、前提检查和稳健性，才能决定这句话能说到哪。
      </>,
    ],
    foot: "显著只是入场券，不是结论本身。",
  },
  "03": {
    kicker: "讲解 · 03 方案",
    title: "为什么先看方法和前提？",
    items: [
      <>
        <b>方法要匹配数据类型和问题</b>：不是越高级越好，任务卡会先限定可选方法。
      </>,
      <>
        <b>前提不满足，结果就不可信</b>：系统会换方法或降级结论，而不是硬算。
      </>,
      <>
        <b>白名单让选择可解释</b>：每个方法为什么被选中，都要能说出来。
      </>,
    ],
    foot: "先问“这个方法配不配”，再问“结果显不显著”。",
  },
  "02": {
    kicker: "讲解 · 02 口径",
    title: "为什么口径要先固定？",
    items: [
      <>
        <b>目标与正类决定比较方向</b>：正类换边，均值差和结论方向都会变。
      </>,
      <>
        <b>类型决定哪些方法可用</b>：连续、计数、分类能问的问题不一样。
      </>,
      <>
        <b>去重和哨兵码改变样本</b>：样本变了，结论不能沿用。
      </>,
    ],
    foot: "口径不是准备工作，它本身就是结论的一部分。",
  },
  "01": {
    kicker: "讲解 · 01 数据",
    title: "为什么数据是第 0 层？",
    items: [
      <>
        <b>数据结构决定能问什么问题</b>：有什么字段、什么类型，决定了可用的检验。
      </>,
      <>
        <b>样本量、缺失和异常会影响每一步</b>：后面的前提检查和区间估计都从这里出发。
      </>,
      <>
        <b>先把数据看清楚</b>：数据没看清，方法和结论都容易站不住。
      </>,
    ],
    foot: "数据不是背景，它是整条检验链的起点。",
  },
  sample_renewal: {
    kicker: "教学示例 · 课程续报",
    title: "这个示例用来测什么？",
    items: [
      <>
        <b>口径敏感性</b>：同一份数据换缺失、离群和拒答码处理，结论会怎么变。
      </>,
      <>
        <b>完整流程</b>：从目标、类型、去重到均值差异与稳健性，一次走完。
      </>,
      <>
        <b>适合第一次体验</b>：默认示例，直接载入就能看完整讲解。
      </>,
    ],
    foot: "想先看“口径如何影响结论”，用它。",
  },
  sample_corr: {
    kicker: "教学示例 · 相关方法",
    title: "这个示例用来测什么？",
    items: [
      <>
        <b>三种相关方法</b>：三对变量分别对应 Pearson、Spearman 和置换相关。
      </>,
      <>
        <b>方法选择的影响</b>：同一份数据换方法，结论和解释会怎么变。
      </>,
      <>
        <b>适合理解 H0</b>：不同方法回答的“没关系”不是同一个意思。
      </>,
    ],
    foot: "想比较“方法差异”，用它。",
  },
  sample_credit: {
    kicker: "教学示例 · 信用评分",
    title: "这个示例用来测什么？",
    items: [
      <>
        <b>真实业务字段</b>：历史实测样例，用来对照类型判定和口径设置。
      </>,
      <>
        <b>目标分布</b>：正负类不均衡时，比例和均值差异的解释要注意什么。
      </>,
      <>
        <b>演示与正式证据的边界</b>：样例只作对照，不替代正式数据结论。
      </>,
    ],
    foot: "想看真实字段长什么样，用它。",
  },
};

export default function useExplanation() {
  const [state, setState] = useState({ key: null, visible: false, pinned: false, style: {} });
  const targetRef = useRef(null);
  const cardRef = useRef(null);
  const showTimer = useRef(null);
  const hideTimer = useRef(null);
  const pinTimer = useRef(null);
  const pinnedRef = useRef(false);

  const clearTimers = useCallback(() => {
    if (showTimer.current) window.clearTimeout(showTimer.current);
    if (hideTimer.current) window.clearTimeout(hideTimer.current);
    if (pinTimer.current) window.clearTimeout(pinTimer.current);
    showTimer.current = null;
    hideTimer.current = null;
    pinTimer.current = null;
  }, []);

  const close = useCallback(() => {
    clearTimers();
    pinnedRef.current = false;
    targetRef.current = null;
    setState({ key: null, visible: false, pinned: false, style: {} });
  }, [clearTimers]);

  const scheduleHide = useCallback(() => {
    if (pinnedRef.current) return;
    if (hideTimer.current) window.clearTimeout(hideTimer.current);
    hideTimer.current = window.setTimeout(() => {
      if (pinnedRef.current) return;
      targetRef.current = null;
      setState({ key: null, visible: false, pinned: false, style: {} });
    }, 140);
  }, []);

  const start = useCallback(
    (key, element) => {
      if (!key || !element || !EXPLANATIONS[key]) return;
      if (pinnedRef.current && targetRef.current === element) return;
      clearTimers();
      pinnedRef.current = false;
      targetRef.current = element;
      setState({ key: null, visible: false, pinned: false, style: {} });

      showTimer.current = window.setTimeout(() => {
        const rect = element.getBoundingClientRect();
        const scrollX = window.scrollX || window.pageXOffset || 0;
        const scrollY = window.scrollY || window.pageYOffset || 0;
        let left = rect.left + scrollX + rect.width / 2 - CARD_WIDTH / 2;
        left = Math.max(16, Math.min(left, document.documentElement.clientWidth - CARD_WIDTH - 16));
        const top = rect.bottom + scrollY + 14;
        const arrow = rect.left + scrollX + rect.width / 2 - left;
        setState({
          key,
          visible: true,
          pinned: false,
          style: {
            left: `${left}px`,
            top: `${top}px`,
            "--arrow-left": `${Math.max(24, Math.min(CARD_WIDTH - 24, arrow))}px`,
          },
        });
        pinTimer.current = window.setTimeout(() => {
          pinnedRef.current = true;
          setState((previous) => (previous.visible ? { ...previous, pinned: true } : previous));
        }, 2400);
      }, 600);
    },
    [clearTimers],
  );

  useEffect(() => {
    function handlePointerDown(event) {
      if (!state.visible) return;
      if (cardRef.current?.contains(event.target)) return;
      if (targetRef.current?.contains(event.target)) return;
      close();
    }
    function handleKeyDown(event) {
      if (event.key === "Escape") close();
    }
    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [state.visible, close]);

  useEffect(() => () => clearTimers(), [clearTimers]);

  const definition = state.key ? EXPLANATIONS[state.key] : null;

  const card = definition
    ? createPortal(
        <div
          ref={cardRef}
          className={`explain-card${state.visible ? " is-visible" : ""}${state.pinned ? " is-pinned" : ""}`}
          style={state.style}
          role="tooltip"
          onMouseEnter={() => {
            if (hideTimer.current) window.clearTimeout(hideTimer.current);
          }}
          onMouseLeave={scheduleHide}
        >
          <div className="explain-progress">
            <i />
          </div>
          <button className="explain-close" type="button" aria-label="关闭讲解" onClick={close}>
            ×
          </button>
          <div className="explain-body">
            <div className="explain-kicker">{definition.kicker}</div>
            <h4>{definition.title}</h4>
            <ol>
              {definition.items.map((item, index) => (
                <li key={index}>{item}</li>
              ))}
            </ol>
            <p className="explain-foot">{definition.foot}</p>
          </div>
        </div>,
        document.body,
      )
    : null;

  return { start, scheduleHide, close, activeKey: state.key, card };
}
