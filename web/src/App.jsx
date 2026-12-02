import { Navigate, Route, Routes } from "react-router-dom";

import DataPage from "./routes/DataPage.jsx";
import IntentPage from "./routes/IntentPage.jsx";
import Landing from "./routes/Landing.jsx";
import ResultPage from "./routes/ResultPage.jsx";
import VariablesPage from "./routes/VariablesPage.jsx";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route path="/data" element={<DataPage />} />
      <Route path="/intent" element={<IntentPage />} />
      <Route path="/variables" element={<VariablesPage />} />
      <Route path="/result" element={<ResultPage />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
