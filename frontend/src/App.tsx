import { BrowserRouter, Routes, Route, useNavigate } from "react-router-dom";
import { Layout } from "@/components/layout";
import { DashboardPage } from "@/pages/Dashboard";
import { MarketAnalysisPage } from "@/pages/MarketAnalysis";
import { PredictionsPage } from "@/pages/Predictions";
import { RiskPage } from "@/pages/Risk";
import { ModelComparisonPage } from "@/pages/ModelComparison";
import { BacktestPage } from "@/pages/Backtest";
import { XAIPage } from "@/pages/XAI";
import { ResearchPage } from "@/pages/Research";

function NotFound() {
  const navigate = useNavigate();
  return (
    <div className="flex flex-col items-center justify-center min-h-[400px] text-center">
      <h2 className="text-2xl font-medium text-foreground mb-2">Page not found</h2>
      <button
        onClick={() => navigate("/")}
        className="btn-ghost mt-4"
      >
        Return to dashboard
      </button>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/market" element={<MarketAnalysisPage />} />
          <Route path="/predictions" element={<PredictionsPage />} />
          <Route path="/risk" element={<RiskPage />} />
          <Route path="/models" element={<ModelComparisonPage />} />
          <Route path="/backtest" element={<BacktestPage />} />
          <Route path="/xai" element={<XAIPage />} />
          <Route path="/research" element={<ResearchPage />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}
