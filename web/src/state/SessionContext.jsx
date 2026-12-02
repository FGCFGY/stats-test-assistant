import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";

import { fetchContext, fetchHealth } from "../api/client.js";

const STORAGE_KEY = "stat_agent_session_id";

const SessionContext = createContext(null);

export function SessionProvider({ children }) {
  const [sessionId, setSessionId] = useState(() => sessionStorage.getItem(STORAGE_KEY));
  const [context, setContext] = useState(null);
  const [status, setStatus] = useState(sessionId ? "loading" : "idle");
  const [error, setError] = useState(null);
  const [llmConfigured, setLlmConfigured] = useState(null);

  useEffect(() => {
    fetchHealth()
      .then((data) => setLlmConfigured(Boolean(data.llm_configured)))
      .catch(() => setLlmConfigured(null));
  }, []);

  const adopt = useCallback((data) => {
    sessionStorage.setItem(STORAGE_KEY, data.session_id);
    setSessionId(data.session_id);
    setContext(data.context ?? null);
    setStatus("ready");
    setError(null);
  }, []);

  const clear = useCallback(() => {
    sessionStorage.removeItem(STORAGE_KEY);
    setSessionId(null);
    setContext(null);
    setStatus("idle");
    setError(null);
  }, []);

  // 刷新页面或 API 重启后：用已存 session_id 拉回 A；不存在就退回未上传态
  useEffect(() => {
    if (!sessionId) return undefined;
    let alive = true;
    setStatus("loading");
    fetchContext(sessionId)
      .then((data) => {
        if (!alive) return;
        setContext(data.context);
        setStatus("ready");
        setError(null);
      })
      .catch((err) => {
        if (!alive) return;
        if (err.code === "SESSION_NOT_FOUND") {
          clear();
        } else {
          setError(err.message);
          setStatus("error");
        }
      });
    return () => {
      alive = false;
    };
  }, [sessionId, clear]);

  const value = useMemo(
    () => ({ sessionId, context, status, error, llmConfigured, adopt, clear }),
    [sessionId, context, status, error, llmConfigured, adopt, clear],
  );

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession() {
  const value = useContext(SessionContext);
  if (!value) throw new Error("useSession 必须在 SessionProvider 内使用");
  return value;
}
