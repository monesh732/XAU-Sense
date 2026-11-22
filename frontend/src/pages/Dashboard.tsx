import { useEffect, useState, useCallback } from "react";
import { api } from "@/api";
import { useApiHealth } from "@/components/layout";
import {
  PageHeader, SectionCard, SignalBadge, RiskBadge, StatusIndicator,
  MetricCard, ErrorState, ErrorBoundary, PageSkeleton,
} from "@/components/ui";
import { formatPercent, formatNumber, formatCurrency, formatDate, decisionColor } from "@/lib/utils";
import { RefreshCw, TrendingUp, Shield, Cpu, Clock, Info } from "lucide-react";
import { CandlestickChart } from "@/components/charts";

/* ================================================================
   Dashboard / Overview Page
   ================================================================ */
export function DashboardPage() {
  const [signal, setSignal] = useState<any>(null);
  const [model, setModel] = useState<any>(null);
  const [ohlc, setOhlc] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [dateRange, setDateRange] = useState<string>("ALL");
  const { status: apiStatus } = useApiHealth();

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [s, m, o] = await Promise.all([
        api.signalLatest(10000),
        api.modelInfo(),
        api.ohlc(2000),
      ]);
      setSignal(s);
      setModel(m);
      setOhlc(o || []);
    } catch (e: any) {
      setError(e.message || "Failed to load dashboard data");
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleRefresh = () => {
    setRefreshing(true);
    loadData();
  };

  if (loading) return <PageSkeleton />;
  if (error && !signal) return <ErrorState message={error} onRetry={handleRefresh} />;

  const price = ohlc.length > 0 ? ohlc[ohlc.length - 1].close : null;
  const prevPrice = ohlc.length > 1 ? ohlc[ohlc.length - 2].close : null;
  const changePct = price && prevPrice ? ((price - prevPrice) / prevPrice) * 100 : 0;
  const lastDate = ohlc.length > 0 ? (ohlc[ohlc.length - 1].date || ohlc[ohlc.length - 1].time) : null;

  const filteredOhlc = filterByDateRange(ohlc, dateRange);

  return (
    <div className="space-y-6 animate-fade-in">
      <PageHeader
        title="Market Overview"
        description="XAUUSD market intelligence and AI-driven decision support"
        actions={
          <button
            onClick={handleRefresh}
            disabled={refreshing}
            className="btn-secondary"
          >
            <RefreshCw size={14} className={refreshing ? 'animate-spin' : ''} />
            {refreshing ? 'Refreshing…' : 'Refresh Analysis'}
          </button>
        }
      />

      {signal?.data_freshness === "STALE" && (
        <div className="flex items-center gap-3 px-4 py-3 rounded-lg bg-yellow-500/8 border border-yellow-500/20">
          <Clock size={16} className="text-yellow-400 shrink-0" />
          <p className="text-body-sm text-yellow-300/80">
            Market data is historical — last candle: {formatDate(signal.data_as_of)}. Predictions reflect the most recent available data.
          </p>
        </div>
      )}

      {/* KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <MetricCard
          title="XAUUSD Price"
          value={price ? formatNumber(price) : "—"}
          subtitle={lastDate ? `Last: ${formatDate(lastDate)}` : "Historical"}
          trend={prevPrice ? { label: "D1", value: changePct, positive: changePct >= 0 } : undefined}
          icon={<TrendingUp size={16} />}
        />
        <MetricCard
          title="AI Decision"
          value={signal?.final_decision || "—"}
          subtitle={signal?.decision_reason?.replace(/_/g, ' ') || ""}
          icon={<Cpu size={16} />}
        />
        <MetricCard
          title="Risk State"
          value={signal?.risk_state || "—"}
          subtitle={`Vol: ${formatPercent(signal?.current_realized_volatility, 3)}`}
          icon={<Shield size={16} />}
        />
        <MetricCard
          title="Model"
          value={model?.model_version || "—"}
          subtitle={`Exp ${model?.feature_experiment} · ${model?.feature_count} features`}
        />
        <MetricCard
          title="System Mode"
          value={signal?.execution_authorized ? "Authorized" : "Research Only"}
          subtitle={`API: ${apiStatus}`}
        />
      </div>

      {/* Main workspace: Chart + Signal Panel */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 lg:gap-6">
        <div className="lg:col-span-2 card flex flex-col overflow-hidden">
          <div className="flex items-center justify-between px-4 py-3 border-b border-subtle">
            <div className="flex items-center gap-3">
              <span className="text-heading-sm text-foreground">XAUUSD</span>
              <span className="text-caption text-surface-500">D1 · Daily</span>
            </div>
            <div className="flex items-center gap-1">
              {["1M", "3M", "6M", "1Y", "ALL"].map((range) => (
                <button
                  key={range}
                  onClick={() => setDateRange(range)}
                  className={`px-2.5 py-1 rounded text-xs font-medium transition-colors ${
                    dateRange === range
                      ? 'bg-gold-500/15 text-gold-400 font-bold'
                      : 'text-surface-500 hover:text-slate-300 hover:bg-white/[0.03]'
                  }`}
                >
                  {range}
                </button>
              ))}
            </div>
          </div>
          <div className="flex-1 min-h-[380px] lg:min-h-[460px]">
            <ErrorBoundary fallback={<div className="flex items-center justify-center h-full text-surface-500 text-sm">Chart temporarily unavailable</div>}>
              <CandlestickChart data={filteredOhlc} />
            </ErrorBoundary>
          </div>
          <div className="flex items-center justify-between px-4 py-2 border-t border-subtle text-caption text-surface-500">
            <span>{filteredOhlc.length} candles</span>
            <span>Latest: {price ? `$${formatNumber(price)}` : '—'} · {formatDate(lastDate)}</span>
          </div>
        </div>

        <div className="space-y-4">
          <SectionCard>
            <div className="flex items-center justify-between mb-5">
              <h2 className="text-heading-md text-foreground">AI Decision</h2>
              <SignalBadge decision={signal?.final_decision || "HOLD"} size="lg" />
            </div>

            <div className="text-center py-4 mb-5">
              <div className={`text-metric-xl font-mono ${decisionColor(signal?.final_decision || "HOLD")}`}>
                {signal?.final_decision || "—"}
              </div>
              <p className="text-caption text-surface-500 mt-1">3-day direction forecast</p>
            </div>

            <div className="space-y-3 mb-5">
              <div>
                <div className="flex items-center justify-between mb-1">
                  <span className="text-body-sm text-surface-400">UP Probability</span>
                  <span className="text-body-sm font-mono text-emerald-400">{formatPercent(signal?.p_up)}</span>
                </div>
                <div className="w-full h-2 rounded-full bg-surface-100 overflow-hidden">
                  <div className="h-full bg-emerald-500 rounded-full transition-all duration-500" style={{ width: `${Math.min((signal?.p_up || 0), 1) * 100}%` }} />
                </div>
              </div>
              <div>
                <div className="flex items-center justify-between mb-1">
                  <span className="text-body-sm text-surface-400">DOWN Probability</span>
                  <span className="text-body-sm font-mono text-red-400">{formatPercent(signal?.p_down)}</span>
                </div>
                <div className="w-full h-2 rounded-full bg-surface-100 overflow-hidden">
                  <div className="h-full bg-red-500 rounded-full transition-all duration-500" style={{ width: `${Math.min((signal?.p_down || 0), 1) * 100}%` }} />
                </div>
              </div>
            </div>

            <div className="space-y-2.5 text-body-sm">
              <div className="flex items-center justify-between">
                <span className="text-surface-500">Risk State</span>
                <RiskBadge state={signal?.risk_state || "—"} />
              </div>
              <div className="flex items-center justify-between">
                <span className="text-surface-500">Confidence Threshold</span>
                <span className="font-mono text-foreground">{formatPercent(signal?.confidence_threshold)}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-surface-500">Exposure</span>
                <span className="font-mono text-foreground">{formatPercent(signal?.exposure_multiplier)}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-surface-500">Position Size</span>
                <span className="font-mono text-foreground">{formatNumber(signal?.recommended_position_size, 2)} lots</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-surface-500">Est. Risk</span>
                <span className="font-mono text-foreground">{formatCurrency(signal?.estimated_risk_amount)}</span>
              </div>
            </div>

            <div className="mt-4 p-3 rounded-lg bg-elevated border border-subtle">
              <p className="text-caption text-surface-500 mb-1">Reason</p>
              <p className="text-body-sm text-surface-400">{signal?.decision_reason?.replace(/_/g, ' ') || "—"}</p>
            </div>
          </SectionCard>

          <SectionCard>
            <div className="flex items-center justify-between">
              <div>
                <p className="text-caption text-surface-500">Data Freshness</p>
                <p className="text-body font-medium text-foreground mt-0.5">{signal?.data_freshness || "—"}</p>
              </div>
              <StatusIndicator status={signal?.data_freshness as any || "UNAVAILABLE"} />
            </div>
            <p className="text-caption text-surface-500 mt-2">
              Entry: {signal?.expected_entry_session} · Exit: {signal?.expected_exit_session}
            </p>
          </SectionCard>
        </div>
      </div>

      {/* Bottom metrics row */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <MetricCard
          title="Realized Volatility (20d)"
          value={formatPercent(signal?.current_realized_volatility, 3)}
          subtitle="Rolling std of daily log returns"
        />
        <MetricCard
          title="Risk Thresholds (Frozen)"
          value={`${formatPercent(signal?.risk_threshold_lo, 3)} / ${formatPercent(signal?.risk_threshold_hi, 3)}`}
          subtitle="33rd / 67th percentile"
        />
        <MetricCard
          title="Annualized Volatility"
          value={formatPercent(signal?.vol_annualized, 2)}
          subtitle="σ × √252"
        />
      </div>

      {signal?.logs && signal.logs.length > 0 && (
        <SectionCard title="Inference Logs" actions={<Info size={14} className="text-surface-500" />} noPadding>
          <div className="p-4 bg-elevated font-mono text-xs overflow-x-auto max-h-48 overflow-y-auto scrollbar-hide rounded-b-xl">
            {signal.logs.map((log: string, i: number) => (
              <div key={i} className="text-surface-500 mb-0.5 leading-relaxed">{log}</div>
            ))}
          </div>
        </SectionCard>
      )}
    </div>
  );
}

function filterByDateRange(data: any[], range: string): any[] {
  if (range === "ALL" || !data.length) return data;

  const months: Record<string, number> = { "1M": 1, "3M": 3, "6M": 6, "1Y": 12 };
  const m = months[range];
  if (!m) return data;

  const lastItem = data[data.length - 1];
  const lastDateStr = lastItem.date || lastItem.time;
  if (!lastDateStr) return data;

  const lastDate = new Date(lastDateStr);
  const cutoff = new Date(lastDate);
  cutoff.setMonth(cutoff.getMonth() - m);
  const cutoffStr = cutoff.toISOString().slice(0, 10);

  return data.filter((d: any) => {
    const dateStr = d.date || d.time;
    return dateStr >= cutoffStr;
  });
}
