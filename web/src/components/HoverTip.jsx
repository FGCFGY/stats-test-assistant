import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

const EMPTY = {
  key: null,
  content: null,
  visible: false,
  placed: false,
  pinned: false,
  progress: false,
  width: 300,
  style: {},
};

export default function useHoverTip() {
  const [state, setState] = useState(EMPTY);
  const cardRef = useRef(null);
  const anchorRef = useRef(null);
  const anchorElRef = useRef(null);
  const widthRef = useRef(300);
  const placementRef = useRef("above");
  const pinnedRef = useRef(false);
  const showTimer = useRef(null);
  const hideTimer = useRef(null);
  const pinTimer = useRef(null);

  const clearTimers = useCallback(() => {
    if (showTimer.current) window.clearTimeout(showTimer.current);
    if (hideTimer.current) window.clearTimeout(hideTimer.current);
    if (pinTimer.current) window.clearTimeout(pinTimer.current);
    showTimer.current = null;
    hideTimer.current = null;
    pinTimer.current = null;
  }, []);

  const hide = useCallback(() => {
    clearTimers();
    pinnedRef.current = false;
    anchorElRef.current = null;
    setState(EMPTY);
  }, [clearTimers]);

  const scheduleHide = useCallback(() => {
    if (pinnedRef.current) return;
    if (showTimer.current) window.clearTimeout(showTimer.current);
    if (hideTimer.current) window.clearTimeout(hideTimer.current);
    hideTimer.current = window.setTimeout(() => {
      if (pinnedRef.current) return;
      clearTimers();
      setState(EMPTY);
    }, 140);
  }, [clearTimers]);

  // 常驻讲解跟随锚点滚动
  const reposition = useCallback(() => {
    const element = anchorElRef.current;
    const card = cardRef.current;
    if (!element || !card) return;
    const rect = element.getBoundingClientRect();
    const vw = document.documentElement.clientWidth;
    const vh = document.documentElement.clientHeight;
    const half = widthRef.current / 2;
    const left = Math.max(12 + half, Math.min(rect.left + rect.width / 2, vw - 12 - half));
    const desired =
      placementRef.current === "below"
        ? rect.bottom + 12
        : rect.top - 12 - card.offsetHeight;
    const top = Math.max(8, Math.min(desired, vh - card.offsetHeight - 8));
    setState((previous) =>
      previous.visible
        ? { ...previous, style: { ...previous.style, left: `${left}px`, top: `${top}px` } }
        : previous,
    );
  }, []);

  const start = useCallback(
    (key, element, options = {}) => {
      if (!key || !element) return;
      clearTimers();
      pinnedRef.current = false;
      anchorElRef.current = element;
      const {
        content = null,
        delay = 180,
        progress = false,
        width = 300,
        placement = "above",
      } = options;
      widthRef.current = width;
      placementRef.current = placement;

      showTimer.current = window.setTimeout(() => {
        const rect = element.getBoundingClientRect();
        const vw = document.documentElement.clientWidth;
        const half = width / 2;
        const left = Math.max(12 + half, Math.min(rect.left + rect.width / 2, vw - 12 - half));
        anchorRef.current = { left, top: rect.top, bottom: rect.bottom };

        setState({
          key,
          content,
          visible: true,
          placed: false,
          pinned: false,
          progress,
          width,
          style: {
            left: `${left}px`,
            top: `${
              placement === "below" ? rect.bottom + 12 : Math.max(8, rect.top - 40)
            }px`,
            width: `${width}px`,
            transform: "translateX(-50%)",
            visibility: "hidden",
          },
        });

        if (progress) {
          pinTimer.current = window.setTimeout(() => {
            pinnedRef.current = true;
            setState((previous) => (previous.visible ? { ...previous, pinned: true } : previous));
          }, 2400);
        }
      }, delay);
    },
    [clearTimers],
  );

  // 量到真实高度后，把讲解框固定贴在锚点上方，永不翻到下方
  useLayoutEffect(() => {
    if (!state.visible || state.placed) return;
    const element = cardRef.current;
    const anchor = anchorRef.current;
    if (!element || !anchor) return;
    const vh = document.documentElement.clientHeight;
    const desired =
      placementRef.current === "below"
        ? anchor.bottom + 12
        : anchor.top - 12 - element.offsetHeight;
    const top = Math.max(8, Math.min(desired, vh - element.offsetHeight - 8));
    setState((previous) =>
      previous.visible
        ? { ...previous, placed: true, style: { ...previous.style, top: `${top}px`, visibility: "visible" } }
        : previous,
    );
  }, [state.visible, state.placed]);

  useEffect(() => {
    if (!state.visible) return undefined;
    function handleScroll() {
      if (pinnedRef.current) reposition();
      else hide();
    }
    function handleKey(event) {
      if (event.key === "Escape") hide();
    }
    function handlePointerDown(event) {
      if (cardRef.current?.contains(event.target)) return;
      if (anchorElRef.current?.contains(event.target)) return;
      hide();
    }
    function handleMouseMove(event) {
      if (pinnedRef.current) return;
      if (cardRef.current?.contains(event.target)) return;
      if (anchorElRef.current?.contains(event.target)) return;
      hide();
    }
    window.addEventListener("scroll", handleScroll, true);
    window.addEventListener("resize", handleScroll);
    window.addEventListener("keydown", handleKey);
    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("mousemove", handleMouseMove);
    return () => {
      window.removeEventListener("scroll", handleScroll, true);
      window.removeEventListener("resize", handleScroll);
      window.removeEventListener("keydown", handleKey);
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("mousemove", handleMouseMove);
    };
  }, [state.visible, hide, reposition]);

  useEffect(() => () => clearTimers(), [clearTimers]);

  const card = state.visible
    ? createPortal(
        <div
          ref={cardRef}
          className={`hover-tip${state.pinned ? " is-pinned" : ""}`}
          style={state.style}
          role="tooltip"
        >
          {state.progress && (
            <div className="hover-tip-progress">
              <i />
            </div>
          )}
          {state.pinned && (
            <button className="hover-tip-close" type="button" aria-label="关闭讲解" onClick={hide}>
              ×
            </button>
          )}
          <div className="hover-tip-body">{state.content}</div>
        </div>,
        document.body,
      )
    : null;

  return { start, scheduleHide, hide, card, activeKey: state.key };
}
