import { useState } from "react";
import { Link, NavLink } from "react-router-dom";

import HistoryDrawer from "./HistoryDrawer.jsx";
import useHoverTip from "./HoverTip.jsx";

const BRAND_MARK = (
  <svg viewBox="0 0 36 36" aria-hidden="true">
    <rect width="36" height="36" rx="10" fill="#123a5c" />
    <path
      d="M5.5 28 C9 28 9.5 12 18 12 C26.5 12 27 28 30.5 28 Z"
      fill="#ffffff"
      opacity=".96"
    />
    <line x1="18" y1="7" x2="18" y2="30" stroke="#5eead4" strokeWidth="2" strokeLinecap="round" />
    <circle cx="18" cy="12" r="2" fill="#5eead4" />
  </svg>
);

const navClass = ({ isActive }) => `topnav-link${isActive ? " is-active" : ""}`;

const NAV_TIPS = {
  glossary: (
    <>
      <div className="hover-tip-kicker">导航 · 术语</div>
      <h4>站内术语页</h4>
      <p className="hover-tip-text">关键词速查，每个词条带百度百科链接。</p>
    </>
  ),
  history: (
    <>
      <div className="hover-tip-kicker">导航 · 记录</div>
      <h4>历史检验记录</h4>
      <p className="hover-tip-text">按照数据源分组，可以调用 AI 模型对检验结果进行解读。</p>
    </>
  ),
};

export default function TopBar({ note, backTo, backLabel = "返回", data }) {
  const [historyOpen, setHistoryOpen] = useState(false);
  const tip = useHoverTip();

  function navTip(key, content) {
    const options = {
      content,
      delay: 600,
      progress: false,
      width: 260,
      placement: "below",
    };
    return {
      onMouseEnter: (event) => tip.start(key, event.currentTarget, options),
      onMouseLeave: tip.scheduleHide,
    };
  }

  return (
    <>
      <header className="topbar">
        <div className="container topbar-inner">
          <div className="topbar-left">
            {backTo ? (
              <>
                <Link className="topbar-back" to={backTo}>
                  ← {backLabel}
                </Link>
                <span className="topbar-divider" aria-hidden="true" />
              </>
            ) : null}
            <Link className="brand" to="/">
              <span className="brand-mark">{BRAND_MARK}</span>
              <span className="brand-name">统计慢镜头</span>
            </Link>
            <nav className="topnav" aria-label="站内导航">
              <NavLink
                className={navClass}
                to="/glossary"
                {...navTip("nav_glossary", NAV_TIPS.glossary)}
                onClick={tip.hide}
              >
                站内术语页
              </NavLink>
              <button
                className="topnav-link"
                type="button"
                aria-haspopup="dialog"
                aria-expanded={historyOpen}
                {...navTip("nav_history", NAV_TIPS.history)}
                onClick={() => {
                  tip.hide();
                  setHistoryOpen(true);
                }}
              >
                检验记录
              </button>
              <NavLink className={navClass} to="/developer">
                开发者信息
              </NavLink>
              <NavLink className={navClass} to="/help">
                使用帮助
              </NavLink>
            </nav>
            {note ? (
              <>
                <span className="topbar-divider" aria-hidden="true" />
                <span className="topbar-note">{note}</span>
              </>
            ) : null}
          </div>
          <div className="topbar-right">
            {data ? (
              <span className="data-chip" title={data}>
                {data}
              </span>
            ) : null}
          </div>
        </div>
      </header>
      <HistoryDrawer open={historyOpen} onClose={() => setHistoryOpen(false)} />
      {tip.card}
    </>
  );
}
