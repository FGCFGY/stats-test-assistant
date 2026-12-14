import { useEffect } from "react";
import { Navigate, Route, Routes } from "react-router-dom";

import DataPage from "./routes/DataPage.jsx";
import DeveloperPage from "./routes/DeveloperPage.jsx";
import GlossaryPage from "./routes/GlossaryPage.jsx";
import HelpPage from "./routes/HelpPage.jsx";
import HistoryInterpretPage from "./routes/HistoryInterpretPage.jsx";
import IntentPage from "./routes/IntentPage.jsx";
import Landing from "./routes/Landing.jsx";
import ResultPage from "./routes/ResultPage.jsx";
import VariablesPage from "./routes/VariablesPage.jsx";

export default function App() {
  useEffect(() => {
    function syncZoom() {
      const zoom = window.innerWidth >= 1360 ? window.innerWidth / 1440 : 1;
      document.documentElement.style.setProperty("--app-zoom", String(zoom));
    }
    syncZoom();
    window.addEventListener("resize", syncZoom);
    return () => window.removeEventListener("resize", syncZoom);
  }, []);

  return (
    <div className="app-canvas">
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/data" element={<DataPage />} />
        <Route path="/intent" element={<IntentPage />} />
        <Route path="/variables" element={<VariablesPage />} />
        <Route path="/result" element={<ResultPage />} />
        <Route path="/history/interpret" element={<HistoryInterpretPage />} />
        <Route path="/glossary" element={<GlossaryPage />} />
        <Route path="/help" element={<HelpPage />} />
        <Route path="/developer" element={<DeveloperPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div>
  );
}
