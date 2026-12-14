import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import {
  fetchPair,
  fetchPrepared,
  fetchVariables,
  prepareAnalysis,
  runAnalysisWithProgress,
} from "../api/client.js";
import ASummaryCard from "../components/ASummaryCard.jsx";
import useHoverTip from "../components/HoverTip.jsx";
import MissingSetup from "../components/MissingSetup.jsx";
import MethodName from "../components/MethodName.jsx";
import RunProgress from "../components/RunProgress.jsx";
import ProportionSetup from "../components/ProportionSetup.jsx";
import Stepper from "../components/Stepper.jsx";
import TopBar from "../components/TopBar.jsx";
import { useSession } from "../state/SessionContext.jsx";
import RelationPanel from "./RelationPanel.jsx";

const VERDICT_LABEL = { pass: "满足", warn: "警示", fail: "不满足", info: "参考" };
const VERDICT_CLASS = { pass: "is-ok", warn: "is-warn", fail: "is-fail" };

const AI_TIP_ON = (
  <>
    <h4 className="hover-tip-title">AI 选方法做什么</h4>
    <p className="hover-tip-text">
      AI 只在白名单内选方法与填参数；统计计算、前提检查与判定仍由确定性代码完成。默认关闭。
    </p>
  </>
);

const AI_TIP_OFF = (
  <>
    <h4 className="hover-tip-title">AI 选方法不可用</h4>
    <p className="hover-tip-text">未配置模型 Key，只能用规则选方法。</p>
  </>
);

function formatNumber(value, digits = 4) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return String(Number(number.toPrecision(digits)));
}

function MethodCard({ prepared, acks, onAck, giveUp, onGiveUp, onStart, runState, runMessage, progressJob }) {
  const method = prepared.method;
  const facts = prepared.facts;
  const bootstrap = prepared.bootstrap;
  const params = method.params ?? {};
  const alpha = params.alpha ?? 0.05;
  const tail = params.tail === "one-sided" ? "单侧" : "双侧";
  const warnings = prepared.warnings ?? [];
  const pending = warnings.filter((item) => item.kind !== "info");
  const pendingAck = pending.filter((item) => item.kind === "ack");
  const permutationWarning = pending.find((item) => item.kind === "permutation");
  const allAcked = pendingAck.every((item) => acks[item.id]);

  return (
    <section className="scheme-card card">
      <div className="scheme-head">
        <div>
          <p className="kicker">Generated plan</p>
          <h2>方案确认</h2>
          <p className="card-sub">方案由规则匹配生成；你只需要处理警示，再确认计算。</p>
        </div>
        <span className="badge badge-ok">已生成</span>
      </div>

      <div className="method-row">
        <span className="badge badge-ok">主方法</span>
        <h3>
          <MethodName code={method.method} label={method.label} />
        </h3>
        <span className="mono">{method.method} · 两组均值差异</span>
        <span className="card-note">
          来源：{method.source === "agent1" ? "AI（agent1）" : method.source === "fallback" ? "规则回退" : "规则"}
        </span>
      </div>

      <div className="plan-grid">
        <div>
          <span>α</span>
          <b className="num">
            {alpha} · {tail}
          </b>
        </div>
        <div>
          <span>B 值</span>
          <b className="num">{bootstrap.B ?? "—"}</b>
        </div>
        <div>
          <span>分析样本</span>
          <b className="num">{formatNumber(prepared.sample_flow.n_analysis, 8)}</b>
        </div>
        <div>
          <span>分组</span>
          <b>
            {facts.group1.label} {facts.group1.n} / {facts.group2.label} {facts.group2.n}
          </b>
        </div>
        <div>
          <span>被检验变量</span>
          <b>{facts.variable}</b>
        </div>
        <div>
          <span>均值差</span>
          <b className="num">{formatNumber(facts.mean_difference)}</b>
        </div>
      </div>

      <div className="chips">
        {prepared.preconditions.map((item) => (
          <span key={item.id} className={`chip ${VERDICT_CLASS[item.verdict] ?? ""}`}>
            {item.name} {VERDICT_LABEL[item.verdict] ?? item.verdict}
          </span>
        ))}
      </div>

      {pending.length > 0 && (
        <div className="warning-box">
          <p className="warning-title">
            {pendingAck.length > 0
              ? `分析前警示信息（${pendingAck.length} 类待确认）`
              : "分析前提示（可选）"}
          </p>
          {pending.map((item) => (
            <div className="warning-item" key={item.id}>
              <b>{item.title}</b>
              <p>{item.message}</p>
              {item.kind === "permutation" ? (
                <label className="ack">
                  <input
                    type="checkbox"
                    checked={giveUp}
                    onChange={(event) => onGiveUp(event.target.checked)}
                  />
                  放弃置换检验，改用 Welch t 快速查看结果（可选，不勾选则按推荐置换执行）
                </label>
              ) : (
                <label className="ack">
                  <input
                    type="checkbox"
                    checked={Boolean(acks[item.id])}
                    onChange={(event) => onAck(item.id, event.target.checked)}
                  />
                  我已知晓，继续
                </label>
              )}
            </div>
          ))}
        </div>
      )}

      {warnings.length === 0 && (
        <p className="hint">未发现需要处理的前提问题。</p>
      )}

      <div className="scheme-actions">
        <button
          className="btn btn-primary"
          type="button"
          disabled={!allAcked || runState === "loading"}
          onClick={onStart}
        >
          {runState === "loading" ? "正在计算…" : "开始计算"}
        </button>
        <span className="hint">
          {runState === "loading"
            ? "置换检验可能耗时数秒；计算完成前不展示任何中间数字。"
            : allAcked
              ? permutationWarning && !giveUp
                ? "警示已确认；将按推荐使用置换检验。"
                : permutationWarning && giveUp
                  ? "警示已确认；已选择改用 Welch t。"
                  : "警示已确认，可以开始计算。"
              : "勾选警示后可开始计算。"}
        </span>
      </div>
      {runState === "loading" && <RunProgress job={progressJob} />}
      {runState === "error" && (
        <div className="load-status is-error" role="alert">
          <b>计算失败</b>
          <span>{runMessage || "请重试；若反复失败，请返回修改方案。"}</span>
        </div>
      )}

      <details className="boundary-box">
        <summary>结论边界（{prepared.boundary.length} 条）</summary>
        <ul>
          {prepared.boundary.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </details>
    </section>
  );
}

export default function VariablesPage() {
  const navigate = useNavigate();
  const { sessionId, context, status, error, llmConfigured } = useSession();

  const [options, setOptions] = useState(null);
  const [optionsState, setOptionsState] = useState({ status: "loading", message: "" });
  const [group, setGroup] = useState("");
  const [variable, setVariable] = useState("");
  const [x, setX] = useState("");
  const [y, setY] = useState("");
  const [relationPrepared, setRelationPrepared] = useState(null);
  const [relationAcked, setRelationAcked] = useState(false);
  const [pair, setPair] = useState(null);
  const [prepared, setPrepared] = useState(null);
  const [prepareState, setPrepareState] = useState({ status: "idle", message: "" });
  const [acks, setAcks] = useState({});
  const [giveUp, setGiveUp] = useState(false);
  const [useLlm, setUseLlm] = useState(false);
  const [runJob, setRunJob] = useState(null);
  const aiTip = useHoverTip();
  const [runState, setRunState] = useState({ status: "idle", message: "" });
  const [propColumn, setPropColumn] = useState("");
  const [propEventLevel, setPropEventLevel] = useState("");
  const [propPrepared, setPropPrepared] = useState(null);
  const [propAcked, setPropAcked] = useState(false);
  const [propPrepareState, setPropPrepareState] = useState({
    status: "idle",
    message: "",
  });
  const [propRunState, setPropRunState] = useState({ status: "idle", message: "" });
  const [qualityColumns, setQualityColumns] = useState([]);
  const [qualityPrepared, setQualityPrepared] = useState(null);
  const [qualityPrepareState, setQualityPrepareState] = useState({
    status: "idle",
    message: "",
  });
  const [qualityRunState, setQualityRunState] = useState({
    status: "idle",
    message: "",
  });

  useEffect(() => {
    if (!sessionId) return;
    setOptionsState({ status: "loading", message: "" });
    fetchVariables(sessionId)
      .then((data) => {
        if (!data.intent) {
          navigate("/intent", { replace: true });
          return;
        }
        setOptions(data);
        if (data.intent === "relation") {
          setX(data.default_x);
          setY(data.default_y);
        } else if (data.intent === "quality") {
          setQualityColumns(data.default_columns ?? []);
        } else if (data.intent === "risk") {
          const defaultName = data.default_column;
          const candidate = (data.binary_candidates ?? []).find(
            (item) => item.name === defaultName,
          );
          setPropColumn(defaultName ?? "");
          setPropEventLevel(
            candidate?.default_event_level_index === null ||
              candidate?.default_event_level_index === undefined
              ? ""
              : candidate.default_event_level_index,
          );
        } else {
          setGroup(data.default_group);
          setVariable(data.default_variable);
        }
        setOptionsState({ status: "ready", message: "" });
      })
      .catch((err) => setOptionsState({ status: "error", message: err.message }));
  }, [sessionId, navigate]);

  useEffect(() => {
    if (!sessionId) return;
    fetchPrepared(sessionId)
      .then((data) => {
        if (data.card_id === "corr_two_vars") {
          setRelationPrepared(data);
          setX(data.x);
          setY(data.y);
          return;
        }
        if (data.card_id === "prop_one_group") {
          setPropPrepared(data);
          setPropColumn(data.column);
          setPropEventLevel(data.event_level_index ?? "");
          return;
        }
        if (data.card_id === "missing_profile") {
          setQualityPrepared(data);
          setQualityColumns(data.selected_columns ?? []);
          return;
        }
        setPrepared(data);
        if (data.facts) {
          setGroup(data.facts.group);
          setVariable(data.facts.variable);
        }
      })
      .catch(() => {
        // 没有方案或 A 已变更时保持空态即可
      });
  }, [sessionId]);

  useEffect(() => {
    if (!sessionId || options?.intent !== "relation" || !x || !y || x === y) {
      setPair(null);
      return undefined;
    }
    let alive = true;
    fetchPair(sessionId, x, y)
      .then((data) => {
        if (alive) setPair(data);
      })
      .catch(() => {
        if (alive) setPair(null);
      });
    return () => {
      alive = false;
    };
  }, [sessionId, options?.intent, x, y, context?.dataset_instance_short]);

  function invalidate() {
    setPrepared(null);
    setAcks({});
    setGiveUp(false);
    setPrepareState({ status: "idle", message: "" });
  }

  async function handleGenerate() {
    if (!sessionId) return;
    setPrepareState({ status: "loading", message: "" });
    try {
      const data = await prepareAnalysis(sessionId, {
        group,
        variable,
        use_llm: useLlm,
      });
      setPrepared(data);
      setAcks({});
      setGiveUp(false);
      setPrepareState({ status: "done", message: "" });
    } catch (err) {
      setPrepareState({ status: "error", message: err.message });
    }
  }

  async function handleRun() {
    if (!sessionId) return;
    setRunState({ status: "loading", message: "" });
    setRunJob(null);
    try {
      await runAnalysisWithProgress(
        sessionId,
        {
          user_choices: { ...acks, give_up_permutation: giveUp },
          give_up_permutation: giveUp,
        },
        setRunJob,
      );
      setRunJob(null);
      navigate("/result");
    } catch (err) {
      setRunState({ status: "error", message: err.message });
    }
  }

  async function handleGenerateRelation(overrideMethod) {
    if (!sessionId) return;
    setPrepareState({ status: "loading", message: "" });
    try {
      const payload = { x, y, use_llm: useLlm };
      if (overrideMethod) payload.method = overrideMethod;
      const data = await prepareAnalysis(sessionId, payload);
      setRelationPrepared(data);
      setRelationAcked(false);
      setPrepareState({ status: "done", message: "" });
    } catch (err) {
      setPrepareState({ status: "error", message: err.message });
    }
  }

  async function handleRunRelation() {
    if (!sessionId) return;
    setRunState({ status: "loading", message: "" });
    try {
      const warningIds = (relationPrepared?.preconditions ?? [])
        .filter((item) => item.verdict === "warn")
        .map((item) => item.id);
      setRunJob(null);
      await runAnalysisWithProgress(
        sessionId,
        {
          user_choices: {
            warnings_acknowledged: Boolean(relationAcked),
            acknowledged_warnings: relationAcked ? warningIds : [],
          },
        },
        setRunJob,
      );
      setRunJob(null);
      navigate("/result");
    } catch (err) {
      setRunState({ status: "error", message: err.message });
    }
  }

  function invalidateProp() {
    setPropPrepared(null);
    setPropAcked(false);
    setPropPrepareState({ status: "idle", message: "" });
    setPropRunState({ status: "idle", message: "" });
  }

  function handlePropColumn(value) {
    const candidate = (options?.binary_candidates ?? []).find(
      (item) => item.name === value,
    );
    setPropColumn(value);
    setPropEventLevel(
      candidate?.default_event_level_index === null ||
        candidate?.default_event_level_index === undefined
        ? ""
        : candidate.default_event_level_index,
    );
    invalidateProp();
  }

  function handlePropEventLevel(value) {
    setPropEventLevel(value === "" ? "" : Number(value));
    invalidateProp();
  }

  async function handleGenerateProp() {
    if (!sessionId) return;
    setPropPrepareState({ status: "loading", message: "" });
    try {
      const data = await prepareAnalysis(sessionId, {
        column: propColumn,
        event_level_index: Number(propEventLevel),
      });
      setPropPrepared(data);
      setPropAcked(false);
      setPropPrepareState({ status: "done", message: "" });
    } catch (err) {
      setPropPrepareState({ status: "error", message: err.message });
    }
  }

  async function handleRunProp() {
    if (!sessionId) return;
    setPropRunState({ status: "loading", message: "" });
    try {
      const warningIds = (propPrepared?.preconditions ?? [])
        .filter((item) => item.verdict === "warn")
        .map((item) => item.id);
      setRunJob(null);
      await runAnalysisWithProgress(
        sessionId,
        {
          user_choices: {
            warnings_acknowledged: Boolean(propAcked),
            acknowledged_warnings: propAcked ? warningIds : [],
          },
        },
        setRunJob,
      );
      setRunJob(null);
      navigate("/result");
    } catch (err) {
      setPropRunState({ status: "error", message: err.message });
    }
  }

  function invalidateQuality() {
    setQualityPrepared(null);
    setQualityPrepareState({ status: "idle", message: "" });
    setQualityRunState({ status: "idle", message: "" });
  }

  function handleQualityToggle(name) {
    setQualityColumns((current) =>
      current.includes(name)
        ? current.filter((item) => item !== name)
        : [...current, name],
    );
    invalidateQuality();
  }

  function handleQualityToggleAll(selectAll) {
    const names = (options?.quality_columns ?? []).map((item) => item.name);
    setQualityColumns(selectAll ? names : []);
    invalidateQuality();
  }

  async function handleGenerateMissing() {
    if (!sessionId || qualityColumns.length === 0) return;
    setQualityPrepareState({ status: "loading", message: "" });
    try {
      const data = await prepareAnalysis(sessionId, {
        columns: qualityColumns,
      });
      setQualityPrepared(data);
      setQualityPrepareState({ status: "done", message: "" });
    } catch (err) {
      setQualityPrepareState({ status: "error", message: err.message });
    }
  }

  async function handleRunMissing() {
    if (!sessionId) return;
    setQualityRunState({ status: "loading", message: "" });
    setRunJob(null);
    try {
      await runAnalysisWithProgress(sessionId, {}, setRunJob);
      setRunJob(null);
      navigate("/result");
    } catch (err) {
      setQualityRunState({ status: "error", message: err.message });
    }
  }

  if (status === "loading" && !context) {
    return (
      <>
        <TopBar note="Step 03 · 变量与方案" />
        <main className="container page">
          <div className="status-card" role="status">
            <h2>正在读取会话…</h2>
          </div>
        </main>
      </>
    );
  }

  if (!sessionId || !context) {
    return (
      <>
        <TopBar note="Step 03 · 变量与方案" />
        <main className="container page">
          <div className="status-card">
            <h2>{status === "error" ? "会话读取失败" : "还没有可分析的数据"}</h2>
            <p>{status === "error" ? error : "请先上传数据并确认口径。"}</p>
            <Link className="btn btn-primary" to="/">
              回到上传
            </Link>
          </div>
        </main>
      </>
    );
  }

  const busy = prepareState.status === "loading";
  const blocked = prepared && prepared.block_reason;

  if (options?.intent === "quality") {
    return (
      <>
        <TopBar note="Step 03 · 变量与方案" />

        <main className="container page">
          <div className="split-layout">
            <ASummaryCard context={context} />

            <div className="split-main">
              <div className="page-head">
                <Link className="back-link" to="/intent">
                  ← 返回意图
                </Link>
                <p className="kicker">STEP 03 · VARIABLES &amp; PLAN</p>
                <h1>选择检查列</h1>
                <p className="lede">
                  默认全选所有列；可以取消不想看的列，至少保留 1 列。本卡只描述缺失，不做检验。
                </p>
                <Stepper active={2} />
              </div>

              <MissingSetup
                candidates={options.quality_columns ?? []}
                selected={qualityColumns}
                onToggle={handleQualityToggle}
                onToggleAll={handleQualityToggleAll}
                prepared={qualityPrepared}
                onGenerate={handleGenerateMissing}
                onRun={handleRunMissing}
                prepareState={qualityPrepareState}
                runState={qualityRunState.status}
                runMessage={qualityRunState.message}
                progressJob={runJob}
                busy={qualityPrepareState.status === "loading"}
              />
            </div>
          </div>
        </main>
      </>
    );
  }

  if (options?.intent === "risk") {
    return (
      <>
        <TopBar note="Step 03 · 变量与方案" />

        <main className="container page">
          <div className="split-layout">
            <ASummaryCard context={context} />

            <div className="split-main">
              <div className="page-head">
                <Link className="back-link" to="/intent">
                  ← 返回意图
                </Link>
                <p className="kicker">STEP 03 · VARIABLES &amp; PLAN</p>
                <h1>选择事件列与事件水平</h1>
                <p className="lede">
                  只列二分类列；事件水平决定比例方向，生成方案后确认前提与样本流。
                </p>
                <Stepper active={2} />
              </div>

              <ProportionSetup
                candidates={options.binary_candidates ?? []}
                column={propColumn}
                eventLevel={propEventLevel}
                onColumn={handlePropColumn}
                onEventLevel={handlePropEventLevel}
                prepared={propPrepared}
                onGenerate={handleGenerateProp}
                onRun={handleRunProp}
                prepareState={propPrepareState}
                runState={propRunState.status}
                runMessage={propRunState.message}
                progressJob={runJob}
                acked={propAcked}
                onAck={setPropAcked}
                busy={propPrepareState.status === "loading"}
              />
            </div>
          </div>
        </main>
      </>
    );
  }

  if (options?.intent === "relation") {
    return (
      <>
        <TopBar note="Step 03 · 变量与方案" />

        <main className="container page">
          <div className="split-layout">
            <ASummaryCard context={context} />

            <div className="split-main">
              <div className="page-head">
                <Link className="back-link" to="/intent">
                  ← 返回意图
                </Link>
                <p className="kicker">STEP 03 · VARIABLES &amp; PLAN</p>
                <h1>选择两个变量</h1>
                <p className="lede">
                  相关不需要分组；先看前提与推荐方法，再确认计算。
                </p>
                <Stepper active={2} />
              </div>

              <RelationPanel
                candidates={options.x_candidates}
                x={x}
                y={y}
                onX={(value) => {
                  setX(value);
                  setRelationPrepared(null);
                  setRelationAcked(false);
                }}
                onY={(value) => {
                  setY(value);
                  setRelationPrepared(null);
                  setRelationAcked(false);
                }}
                prepared={relationPrepared}
                onGenerate={handleGenerateRelation}
                onRun={handleRunRelation}
                prepareState={prepareState}
                runState={runState.status}
                runMessage={runState.message}
                progressJob={runJob}
                acked={relationAcked}
                onAck={setRelationAcked}
                busy={busy}
                pair={pair}
                useLlm={useLlm}
                onUseLlm={setUseLlm}
              />
            </div>
          </div>
        </main>
      </>
    );
  }

  return (
    <>
      <TopBar note="Step 03 · 变量与方案" />

      <main className="container page">
        <div className="split-layout">
          <ASummaryCard context={context} />

          <div className="split-main">
            <div className="page-head">
              <Link className="back-link" to="/intent">
                ← 返回意图
              </Link>
              <p className="kicker">STEP 03 · VARIABLES &amp; PLAN</p>
              <h1>选择变量与方案</h1>
              <p className="lede">
                先选分组和被检验变量；生成方案后，确认内容直接出现在下方，不再跳新页面。
              </p>
              <Stepper active={2} />
            </div>

            <section className="card">
              <div className="card-head">
                <div>
                  <h2>变量选择</h2>
                  <p className="card-sub">分组默认是目标变量；被检验变量只列出连续或计数列。</p>
                </div>
                <span className="card-note">比较 · 两组均值差异</span>
              </div>

              {optionsState.status === "error" && (
                <div className="load-status is-error" role="alert">
                  <b>变量读取失败</b>
                  <span>{optionsState.message}</span>
                </div>
              )}

              {optionsState.status === "loading" && (
                <div className="load-status is-loading" role="status">
                  <b>正在读取变量候选…</b>
                </div>
              )}

              {options && (
                <>
                  <div className="form-row">
                    <label className="field">
                      <span>分组变量</span>
                      <select
                        value={group}
                        disabled={busy}
                        onChange={(event) => {
                          setGroup(event.target.value);
                          invalidate();
                        }}
                      >
                        {options.group_candidates.map((item) => (
                          <option key={item.column} value={item.column}>
                            {item.column}（{item.type}，{item.n_levels} 组）
                          </option>
                        ))}
                      </select>
                    </label>

                    <label className="field">
                      <span>被检验变量</span>
                      <select
                        value={variable}
                        disabled={busy}
                        onChange={(event) => {
                          setVariable(event.target.value);
                          invalidate();
                        }}
                      >
                        {options.variable_candidates.map((item) => (
                          <option key={item.name} value={item.name}>
                            {item.name}（{item.type}，缺失 {(item.missing_rate * 100).toFixed(1)}%）
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>

                  <div
                    className={`ai-option${useLlm ? " is-on" : ""}`}
                    onMouseEnter={(event) =>
                      aiTip.start("ai-option", event.currentTarget, {
                        content: llmConfigured === false ? AI_TIP_OFF : AI_TIP_ON,
                        width: 330,
                      })
                    }
                    onMouseLeave={aiTip.scheduleHide}
                    onFocus={(event) =>
                      aiTip.start("ai-option", event.currentTarget, {
                        content: llmConfigured === false ? AI_TIP_OFF : AI_TIP_ON,
                        width: 330,
                      })
                    }
                    onBlur={aiTip.scheduleHide}
                  >
                    <div className="ai-option-text">
                      <b>使用 AI 选方法</b>
                      <span>可选 · agent1</span>
                    </div>
                    <button
                      className={`ai-switch${useLlm ? " is-on" : ""}`}
                      type="button"
                      role="switch"
                      aria-checked={useLlm}
                      aria-label="使用 AI 选方法"
                      disabled={llmConfigured === false}
                      onClick={() => {
                        setUseLlm((value) => !value);
                        invalidate();
                      }}
                    >
                      <i aria-hidden="true" />
                    </button>
                  </div>
                  {aiTip.card}

                  <div className="selection-actions">
                    <button
                      className="btn btn-primary"
                      type="button"
                      disabled={busy || !group || !variable}
                      onClick={handleGenerate}
                    >
                      {busy ? "正在检查前提…" : prepared ? "重新生成方案" : "生成方案"}
                    </button>
                    <span className="hint">修改任意变量后，下方方案会失效，需要重新生成。</span>
                  </div>
                </>
              )}

              {prepareState.status === "error" && (
                <div className="load-status is-error" role="alert">
                  <b>方案生成失败</b>
                  <span>{prepareState.message}</span>
                </div>
              )}
            </section>

            {blocked && (
              <section className="card blocked-card">
                <div className="card-head">
                  <h2>方案被阻断</h2>
                  <span className="badge badge-danger">blocked</span>
                </div>
                <p className="blocked-reason">{prepared.block_reason}</p>
                <p className="hint">
                  阻断不生成任何统计数字；请调整变量、目标或数据口径后重新生成方案。
                </p>
                <button className="btn btn-secondary" type="button" onClick={invalidate}>
                  返回修改
                </button>
              </section>
            )}

            {prepared && !blocked && prepared.method && (
              <MethodCard
                prepared={prepared}
                acks={acks}
                onAck={(id, checked) => setAcks((value) => ({ ...value, [id]: checked }))}
                giveUp={giveUp}
                onGiveUp={setGiveUp}
                onStart={handleRun}
                runState={runState.status}
                runMessage={runState.message}
                progressJob={runJob}
              />
            )}

            {!prepared && prepareState.status !== "loading" && (
              <p className="hint scheme-empty">
                生成方案后，这里会显示方法、B 值、前提检查、警示与结论边界。
              </p>
            )}
          </div>
        </div>
      </main>
    </>
  );
}
