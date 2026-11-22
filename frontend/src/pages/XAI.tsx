import { useEffect, useState, useCallback } from "react";
import { api } from "@/api";
import { PageHeader, SectionCard, ErrorState, PageSkeleton } from "@/components/ui";
import { formatNumber } from "@/lib/utils";
import { Info, Download, Maximize2, X } from "lucide-react";

export function XAIPage() {
  const [featureImportance, setFeatureImportance] = useState<any[]>([]);
  const [shap, setShap] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [enlargedImage, setEnlargedImage] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [fi, sh] = await Promise.all([
        api.featureImportance("A"),
        api.shap(),
      ]);
      setFeatureImportance(fi || []);
      setShap(sh || {});
    } catch (e: any) {
      setError(e.message || "Failed to load explainability data");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) return <PageSkeleton />;
  if (error && !featureImportance.length) return <ErrorState message={error} onRetry={loadData} />;

  const topFeatures = featureImportance.slice(0, 15);
  const maxImportance = topFeatures.length > 0 ? Math.max(...topFeatures.map(f => f.importance || 0)) : 1;

  const formatPlotTitle = (path: string) => {
    const filename = path.split("/").pop() || "";
    if (filename.includes("beeswarm")) return "SHAP Summary Beeswarm (Impact on Output)";
    if (filename.includes("mean_abs_bar")) return "Mean Absolute SHAP Feature Importance";
    if (filename.includes("waterfall")) {
      const match = filename.match(/\d+/);
      return `SHAP Waterfall Decomposition (Sample #${match ? match[0] : "1"})`;
    }
    return filename.replace(".png", "").replace(/_/g, " ").toUpperCase();
  };

  return (
    <div className="space-y-6 animate-fade-in">
      <PageHeader
        title="Explainable AI & Model Interpretability (SHAP)"
        description="Global feature attribution, SHAP game-theoretic value distributions, and individual prediction waterfalls"
      />

      <div className="card p-4 lg:p-5 border-l-4 border-l-info bg-blue-500/[0.04]">
        <div className="flex items-start gap-3">
          <Info size={18} className="text-info shrink-0 mt-0.5" />
          <div className="text-body-sm text-surface-300">
            <strong className="text-foreground">Scientific Interpretability Protocol:</strong> SHAP (SHapley Additive exPlanations) values decompose the model's log-odds output into marginal contributions per feature. <span className="text-info font-medium">SHAP importance reflects model attribution, not financial causation</span>. High feature importance indicates heavy reliance by the decision tree splits, not an economic guarantee of market direction.
          </div>
        </div>
      </div>

      <SectionCard
        title="Global Gini & MDI Feature Importance (Top 15 Features)"
        subtitle="Random Forest v1.0 (Experiment A — 31 technical indicators)"
        actions={<span className="text-caption text-surface-500 font-mono">31 Total Input Features</span>}
      >
        <div className="space-y-2.5 mt-2">
          {topFeatures.map((f, i) => {
            const pct = maxImportance > 0 ? (f.importance / maxImportance) * 100 : 0;
            return (
              <div key={f.feature} className="flex items-center gap-3 p-2.5 rounded-lg bg-elevated/70 border border-subtle/50 hover:bg-elevated transition-colors">
                <span className="w-6 h-6 rounded-md bg-gold-500/10 text-gold-400 font-mono flex items-center justify-center text-xs font-bold shrink-0">
                  #{i + 1}
                </span>
                <span className="text-body-sm font-mono text-foreground font-medium w-44 lg:w-56 shrink-0 truncate">
                  {f.feature}
                </span>
                <div className="flex-1 h-3 rounded-full bg-surface-100 overflow-hidden mx-2">
                  <div
                    className="h-full bg-gold-500 rounded-full transition-all duration-500"
                    style={{ width: `${pct}%` }}
                  />
                </div>
                <span className="font-mono text-caption text-surface-400 w-16 text-right tabular-nums">
                  {formatNumber(f.importance, 4)}
                </span>
              </div>
            );
          })}
        </div>
      </SectionCard>

      <SectionCard
        title="SHAP Interpretability Visualizations"
        subtitle="Empirical artifacts generated via TreeExplainer on out-of-sample test folds"
      >
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {(shap?.images || []).map((imgSrc: string) => {
            const fullUrl = api.shapImageUrl(imgSrc);
            const title = formatPlotTitle(imgSrc);
            return (
              <div key={imgSrc} className="card-elevated p-4 flex flex-col group">
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-body font-semibold text-foreground truncate pr-2">{title}</h3>
                  <button
                    onClick={() => setEnlargedImage(fullUrl)}
                    className="p-1.5 rounded-md text-surface-500 hover:text-foreground hover:bg-white/[0.05] transition-colors"
                    title="Enlarge plot"
                  >
                    <Maximize2 size={14} />
                  </button>
                </div>
                <div
                  className="w-full bg-white rounded-lg p-2 flex items-center justify-center overflow-hidden cursor-pointer"
                  onClick={() => setEnlargedImage(fullUrl)}
                >
                  <img
                    src={fullUrl}
                    alt={title}
                    className="w-full h-auto max-h-[320px] object-contain group-hover:scale-[1.01] transition-transform duration-200"
                    loading="lazy"
                  />
                </div>
                <p className="text-caption text-surface-500 mt-3 text-center">
                  Click to inspect full resolution
                </p>
              </div>
            );
          })}
        </div>

        {shap?.csv && Object.keys(shap.csv).length > 0 && (
          <div className="mt-6 pt-4 border-t border-subtle">
            <span className="text-caption font-semibold text-surface-500 uppercase tracking-wider block mb-2.5">
              Associated Research CSV Artifacts
            </span>
            <div className="flex flex-wrap gap-2">
              {Object.entries(shap.csv).map(([name, url]) => (
                <a
                  key={name}
                  href={api.shapImageUrl(String(url))}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn-secondary text-xs"
                >
                  <Download size={12} />
                  {name}
                </a>
              ))}
            </div>
          </div>
        )}
      </SectionCard>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <SectionCard
          title="Experiment A (31 Technical Features)"
          subtitle="Direct price transformations and volume proxies"
        >
          <div className="text-body-sm text-surface-300 space-y-2">
            <p>• <strong>Lagged Returns:</strong> 1-day, 2-day, 3-day, 4-day, 5-day log return series</p>
            <p>• <strong>Momentum & Ratios:</strong> mom_3, mom_5, mom_10, mom_20, SMA ratios (5/20, 20/50)</p>
            <p>• <strong>Oscillators:</strong> 14-day RSI, MACD line, signal line, histogram</p>
            <p>• <strong>Volatility:</strong> 14-day Normalized ATR %, rolling 5/10/20-day realized volatility</p>
            <p>• <strong>Candle Anatomy:</strong> Range %, body %, upper wick %, lower wick %, tick volume z-score, DOW</p>
          </div>
        </SectionCard>

        <SectionCard
          title="Experiment B (45 Features = 31 Tech + 14 Macro)"
          subtitle="Cross-asset intermarket inputs (DXY, VIX, US10Y, SPX, Silver)"
        >
          <div className="text-body-sm text-surface-300 space-y-2">
            <p>• <strong>US Dollar Index (DXY):</strong> 1-day and 5-day percentage returns</p>
            <p>• <strong>CBOE Volatility (VIX):</strong> Absolute level, 1-day change, 5-day change</p>
            <p>• <strong>US 10-Year Treasury Yield:</strong> Absolute yield %, 1-day bps change, 5-day bps change (conservative 48h publication lag)</p>
            <p>• <strong>S&P 500 Equity Index:</strong> 1-day and 5-day percentage returns</p>
            <p>• <strong>Silver & Ratios:</strong> Silver 1d/5d returns and Gold/Silver price ratio</p>
          </div>
        </SectionCard>
      </div>

      {enlargedImage && (
        <div
          className="fixed inset-0 z-50 bg-black/85 backdrop-blur-md flex items-center justify-center p-4 lg:p-8 animate-fade-in"
          onClick={() => setEnlargedImage(null)}
        >
          <div
            className="relative max-w-5xl w-full bg-white rounded-xl p-4 shadow-2xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              onClick={() => setEnlargedImage(null)}
              className="absolute top-4 right-4 p-2 rounded-full bg-charcoal-950/80 text-white hover:bg-charcoal-950 transition-colors"
            >
              <X size={18} />
            </button>
            <img
              src={enlargedImage}
              alt="Enlarged visualization"
              className="w-full h-auto max-h-[85vh] object-contain"
            />
          </div>
        </div>
      )}
    </div>
  );
}
