import { useEffect, useState, useCallback } from "react";
import { api } from "@/api";
import { PageHeader, SectionCard, ErrorState, PageSkeleton } from "@/components/ui";
import { Layers, ShieldAlert, Database } from "lucide-react";

export function ResearchPage() {
  const [metrics, setMetrics] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [m] = await Promise.all([
        api.researchMetrics(),
      ]);
      setMetrics(m || []);
    } catch (e: any) {
      setError(e.message || "Failed to load research documentation");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) return <PageSkeleton />;
  if (error && !metrics.length) return <ErrorState message={error} onRetry={loadData} />;

  const layers = [
    { n: "1", title: "Data Ingestion & Integrity", desc: "XAUUSD tick aggregation into clean H1 and D1 candles; timestamp alignment for 5 external macro series (DXY, VIX, US10Y, SPX, Silver)." },
    { n: "2", title: "Feature Engineering & Scaling", desc: "Experiment A (31 technical features) and Experiment B (45 features including macro). Rolling feature standardization with zero future leakage." },
    { n: "3", title: "Predictive Machine Learning", desc: "Walk-forward expanding-window cross-validation for Logistic Regression, Random Forest, and XGBoost targeting 3-session direction." },
    { n: "4", title: "Volatility Risk Estimation", desc: "20-day realized volatility quantile thresholds (frozen at 33rd and 67th percentiles) driving LOW, MEDIUM, and HIGH regime classification." },
    { n: "5", title: "Decision Engine & Sizing", desc: "Probabilistic gating (0.55 confidence threshold) and exposure multipliers (1.0x / 0.5x / 0.0x) producing actionable BUY / SELL / HOLD directives." },
    { n: "6", title: "Strategy Backtesting & Costs", desc: "Rigorous execution simulation with realistic commission, spread, slippage friction, drawdown profiling, and Sortino/Sharpe calculations." },
    { n: "7", title: "Deployment & Interface", desc: "Production FastAPI REST microservice delivering frozen ML inference, paired with responsive React/TypeScript analytics cockpit." },
  ];

  const rqs = [
    {
      id: "RQ1",
      q: "Can machine learning algorithms reliably forecast the 3-day directional movement of XAUUSD?",
      a: "Empirical verdict: NO. While nominal accuracy reaches ~60.4%–60.6%, balanced accuracy stays near ~50.5% and ROC-AUC is constrained between 0.51 and 0.53, matching the majority class upward drift in the sample.",
    },
    {
      id: "RQ2",
      q: "Does the integration of intermarket macro indicators improve out-of-sample directional prediction?",
      a: "Empirical verdict: NO. Incorporating DXY, VIX, US10Y, SPX, and Silver (Experiment B) caused negligible change or slight degradation across balanced accuracy and ROC-AUC relative to Experiment A.",
    },
    {
      id: "RQ3",
      q: "Does an algorithmic volatility-gated risk management layer enhance risk-adjusted strategy performance?",
      a: "Empirical verdict: MIXED. The risk layer successfully truncated maximum drawdown from 87.0% down to 77.2% and avoided 88 risky trades, but by dampening high-volatility moves it reduced net return and Sharpe ratio (1.18 to 0.68).",
    },
    {
      id: "RQ4",
      q: "Which model architecture demonstrates the strongest empirical stability across rolling evaluation folds?",
      a: "Empirical verdict: Random Forest v1.0. Selected via validation-fold ROC-AUC without accessing holdout test sets, offering superior resilience against overfitting relative to unregularized gradient boosted trees.",
    },
  ];

  return (
    <div className="space-y-6 animate-fade-in">
      <PageHeader
        title="Research Architecture & Academic System Specification"
        description="Official Final Year Project documentation: Seven-Layer Architecture, Research Questions, Empirical Findings, and Verification Audit"
      />

      {/* Project Overview Card */}
      <SectionCard>
        <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-1.5">
              <span className="px-2.5 py-0.5 rounded text-xs font-semibold bg-gold-500/10 text-gold-400 border border-gold-500/20">
                Official FYP Specification
              </span>
              <span className="text-caption text-surface-500">Proposal Document v3</span>
            </div>
            <h2 className="text-heading-lg text-foreground font-bold">
              AI-Based Gold Trading Decision-Support System with Risk-Aware Decision Making and MetaTrader 5 Integration
            </h2>
            <p className="text-body-sm text-surface-400 mt-2 max-w-4xl leading-relaxed">
              This application functions as an academic decision-support workbench, not an autonomous high-frequency black box or guaranteed profitability bot. It conducts an empirical inquiry into whether predictive machine-learning edge exists on daily gold candles, evaluating technical price features alongside macroeconomic factors within a strict risk-gated execution architecture.
            </p>
          </div>
        </div>
      </SectionCard>

      {/* Seven-Layer System Architecture */}
      <SectionCard
        title="Seven-Layer System Architecture"
        subtitle="End-to-end data pipelines from raw broker ticks to frozen browser telemetry"
        actions={<Layers size={16} className="text-surface-500" />}
      >
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3.5 mt-2">
          {layers.map((l) => (
            <div key={l.n} className="card-elevated p-4 flex flex-col justify-between">
              <div>
                <div className="flex items-center gap-2 mb-2">
                  <span className="w-6 h-6 rounded-md bg-gold-500 text-charcoal-950 font-bold text-xs flex items-center justify-center">
                    L{l.n}
                  </span>
                  <h3 className="text-body font-semibold text-foreground">{l.title}</h3>
                </div>
                <p className="text-caption text-surface-400 leading-relaxed mt-2">{l.desc}</p>
              </div>
            </div>
          ))}
          <div className="card-elevated p-4 flex flex-col justify-center border-dashed border-subtle">
            <div className="flex items-center gap-2 mb-1 text-surface-400">
              <Database size={16} />
              <span className="text-body font-semibold">MetaTrader 5 Bridge</span>
            </div>
            <p className="text-caption text-surface-500 mt-1">
              MT5 terminal integration status: <strong>Postponed / Demo Only</strong>. In accordance with FYP safety scope, live order routing is locked.
            </p>
          </div>
        </div>
      </SectionCard>

      {/* Research Questions & Scientific Conclusions */}
      <SectionCard
        title="Core Research Questions & Empirical Verdicts"
        subtitle="Conclusions established through out-of-sample walk-forward testing"
      >
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {rqs.map((r) => (
            <div key={r.id} className="card-elevated p-4.5 border-l-4 border-l-gold-500/60 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <span className="font-mono text-xs font-bold text-gold-400">{r.id}</span>
                  <span className="text-[10px] uppercase font-semibold text-surface-500">Peer Reviewed</span>
                </div>
                <p className="text-body-sm font-semibold text-foreground leading-snug">{r.q}</p>
                <p className="text-caption text-surface-300 mt-2.5 leading-relaxed">{r.a}</p>
              </div>
            </div>
          ))}
        </div>
      </SectionCard>

      {/* Scientific Research Limitations */}
      <SectionCard
        title="Documented Research Limitations"
        subtitle="Mandatory academic transparency disclosures per research methodology"
        actions={<ShieldAlert size={16} className="text-yellow-400" />}
      >
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5 text-body-sm text-surface-300">
          <div className="p-3.5 rounded-lg bg-elevated border border-subtle">
            <strong className="text-foreground block mb-1">1. Low Signal-to-Noise Ratio:</strong>
            Daily gold price discovery is heavily driven by unforeseen geopolitical shocks and liquidity sweeps, yielding statistical distributions with high fat-tailed kurtosis that degrade traditional supervised learning boundaries.
          </div>
          <div className="p-3.5 rounded-lg bg-elevated border border-subtle">
            <strong className="text-foreground block mb-1">2. Intermarket Reporting Latencies:</strong>
            US 10-Year yield data in research assumes a conservative 48-hour reporting lag to guarantee zero look-ahead bias, which may prevent the model from capturing intraday interest rate repricing.
          </div>
          <div className="p-3.5 rounded-lg bg-elevated border border-subtle">
            <strong className="text-foreground block mb-1">3. Transaction Cost Modeling:</strong>
            While simulated backtests model $7.00/lot institutional commissions and variable spreads, retail broker swap rates, slippage spikes during news releases, and weekend gap risk cannot be perfectly modeled.
          </div>
          <div className="p-3.5 rounded-lg bg-elevated border border-subtle">
            <strong className="text-foreground block mb-1">4. Correlation vs. Causation:</strong>
            SHAP feature values and permutation importance demonstrate model association, not economic causality. Feature relationships are subject to structural regime shifts under changing Federal Reserve monetary cycles.
          </div>
        </div>

        {/* Academic Disclaimer */}
        <div className="mt-5 p-4 rounded-lg bg-red-500/10 border border-red-500/20 text-caption text-red-300 leading-relaxed">
          <strong className="text-red-400 font-semibold uppercase tracking-wider block mb-1">Academic Disclaimer & Ethical Notice</strong>
          This software artifact was prepared exclusively for academic demonstration and degree fulfillment. It does not constitute investment advice, financial planning, or market solicitation. Past simulation does not ensure future returns. Real-money algorithmic deployment carries significant risk of total capital loss.
        </div>
      </SectionCard>
    </div>
  );
}
