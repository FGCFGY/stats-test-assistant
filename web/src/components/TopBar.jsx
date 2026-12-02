import { Link } from "react-router-dom";

export default function TopBar({ note, backTo, backLabel = "返回", data }) {
  return (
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
            <span className="brand-mark">统</span>
            <span className="brand-name">统计检验助手</span>
          </Link>
          {note ? (
            <>
              <span className="topbar-divider" aria-hidden="true" />
              <span className="topbar-note">{note}</span>
            </>
          ) : null}
        </div>
        {data ? (
          <span className="data-chip" title={data}>
            {data}
          </span>
        ) : null}
      </div>
    </header>
  );
}
