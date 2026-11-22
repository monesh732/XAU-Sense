import { useEffect, useState, useCallback } from "react";
import { api } from "@/api";
import { PageHeader, SectionCard, MetricCard, ErrorState, ErrorBoundary, PageSkeleton } from "@/components/ui";
import { formatNumber, formatDate, formatPercent } from "@/lib/utils";
import { Activity, Globe, TrendingUp, Layers, Sliders } from "lucide-react";
import { CandlestickChart } from "@/components/charts";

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

export function MarketAnalysisPage() {
  const [ohlc, setOhlc] = useState<any[]>([]);
  const [indicators, setIndicators] = useState<any[]>([]);
  const [external, setExternal] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [dateRange, setDateRange] = useState("ALL");

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [o, ind, ext] = await Promise.all([
        api.ohlc(2000),
        api.indicators(2000),
        api.external(2000),
      ]);
      setOhlc(o || []);
      setIndicators(ind || []);
      setExternal(ext || []);
    } catch (e: any) {
      setError(e.message || "Failed to load market data");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) return <PageSkeleton />;
  if (error && !ohlc.length) return <ErrorState message={error} onRetry={loadData} />;

  const latestPrice = ohlc.length > 0 ? ohlc[ohlc.length - 1].close : 0;
  const prevPrice = ohlc.length > 1 ? ohlc[ohlc.length - 2].close : 0;
  const changePct = prevPrice ? ((latestPrice - prevPrice) / prevPrice) * 100 : 0;
  const lastDate = ohlc.length > 0 ? (ohlc[ohlc.length - 1].date || ohlc[ohlc.length - 1].time) : null;

  const latestTech = indicators.length > 0 ? indicators[indicators.length - 1] : {};
  const latestExt = external.length > 0 ? external[external.length - 1] : {};

  const filteredOhlc = filterByDateRange(ohlc, dateRange);

  return (
    <div className="space-y-6 animate-fade-in">
      <PageHeader
        title="Market Analysis"
        description="Interactive XAUUSD technical analysis, indicator telemetry, and cross-asset external market context"
      />

      {/* KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 lg:gap-4">
        <MetricCard
          title="XAUUSD Current Close"
          value={formatNumber(latestPrice)}
          subtitle={lastDate ? `Session: ${formatDate(lastDate)}` : "Historical"}
          trend={prevPrice ? { label: "D1", value: changePct, positive: changePct >= 0 } : undefined}
          icon={<TrendingUp size={16} />}
        />
        <MetricCard
          title="Timeframe"
          value="D1 (Daily)"
          subtitle="Fixed research prediction horizon"
          icon={<Activity size={16} />}
        />
        <MetricCard
          title="Clean Sample Count"
          value={ohlc.length.toLocaleString()}
          subtitle="Processed historical bars"
          icon={<Layers size={16} />}
        />
        <MetricCard
          title="Last Candle Date"
          value={formatDate(lastDate)}
          subtitle="Static research dataset"
          icon={<Globe size={16} />}
        />
      </div>

      {/* Primary Candlestick Chart */}
      <SectionCard noPadding className="overflow-hidden flex flex-col">
        <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-subtle">
          <div className="flex items-center gap-3">
            <h2 className="text-heading-md text-foreground">XAUUSD Daily Price Action</h2>
            <span className="text-caption text-surface-500 font-mono">D1 Candlesticks</span>
          </div>
          <div className="flex items-center gap-1 bg-elevated p-1 rounded-lg border border-subtle">
            {["1M", "3M", "6M", "1Y", "ALL"].map((range) => (
              <button
                key={range}
                onClick={() => setDateRange(range)}
                className={`px-2.5 py-1 rounded text-xs font-medium transition-colors ${
                  dateRange === range
                    ? "bg-gold-500 text-charcoal-950 font-semibold"
                    : "text-surface-500 hover:text-foreground hover:bg-white/[0.04]"
                }`}
              >
                {range}
              </button>
            ))}
          </div>
        </div>

        <div className="p-2 min-h-[460px] lg:min-h-[520px]">
          <ErrorBoundary fallback={<div className="h-[460px] flex items-center justify-center text-surface-500 text-sm">Chart rendering issue</div>}>
            <CandlestickChart data={filteredOhlc} height={500} />
          </ErrorBoundary>
        </div>

        <div className="flex items-center justify-between px-5 py-2.5 border-t border-subtle text-caption text-surface-500">
          <span>Active view: {filteredOhlc.length} candles</span>
          <span className="font-mono">Open: {filteredOhlc[filteredOhlc.length - 1]?.open} · High: {filteredOhlc[filteredOhlc.length - 1]?.high} · Low: {filteredOhlc[filteredOhlc.length - 1]?.low} · Close: {filteredOhlc[filteredOhlc.length - 1]?.close}</span>
        </div>
      </SectionCard>

      {/* Technical Indicators Panel */}
      <SectionCard
        title="Technical Indicator Telemetry"
        subtitle="Computed on rolling D1 close series for feature experiment A (31 technical features)"
        actions={<Sliders size={16} className="text-surface-500" />}
      >
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
          {[
            { label: "RSI (14)", val: latestTech?.rsi_14, fmt: (v: number) => formatNumber(v, 2), desc: "Relative Strength" },
            { label: "MACD", val: latestTech?.macd, fmt: (v: number) => formatNumber(v, 4), desc: "12/26 EMA diff" },
            { label: "MACD Signal", val: latestTech?.macd_signal, fmt: (v: number) => formatNumber(v, 4), desc: "9 EMA of MACD" },
            { label: "ATR (14 %)", val: latestTech?.atr_14_pct, fmt: (v: number) => formatPercent(v, 3), desc: "Norm true range" },
            { label: "Volatility (20d)", val: latestTech?.vol_20, fmt: (v: number) => formatPercent(v, 3), desc: "Log-ret rolling std" },
            { label: "Momentum (20)", val: latestTech?.mom_20, fmt: (v: number) => formatPercent(v, 2), desc: "20-day rate of change" },
          ].map((item) => (
            <div key={item.label} className="card-elevated p-3.5">
              <p className="text-caption text-surface-500 font-medium">{item.label}</p>
              <div className="text-metric-md font-mono text-foreground mt-1 tabular-nums">
                {item.val !== undefined && item.val !== null ? item.fmt(item.val) : "—"}
              </div>
              <p className="text-[11px] text-surface-500 mt-1">{item.desc}</p>
            </div>
          ))}
        </div>
      </SectionCard>

      {/* External Macro Indicators Panel */}
      <SectionCard
        title="External Macro Indicators (Experiment B)"
        subtitle="Intermarket features synchronized to daily gold close timestamps"
        actions={<Globe size={16} className="text-surface-500" />}
      >
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
          <div className="card-elevated p-4">
            <div className="flex items-center justify-between mb-1">
              <span className="text-caption font-semibold text-surface-500 uppercase">US Dollar Index (DXY)</span>
            </div>
            <div className="text-lg font-mono font-bold text-foreground">
              {latestExt?.dxy_ret1 !== undefined ? formatPercent(latestExt?.dxy_ret1, 2) : "—"}
            </div>
            <p className="text-caption text-surface-500 mt-1">5d ret: {formatPercent(latestExt?.dxy_ret5, 2)}</p>
          </div>

          <div className="card-elevated p-4">
            <div className="flex items-center justify-between mb-1">
              <span className="text-caption font-semibold text-surface-500 uppercase">VIX Volatility Index</span>
            </div>
            <div className="text-lg font-mono font-bold text-foreground">
              {latestExt?.vix_level !== undefined ? formatNumber(latestExt?.vix_level, 2) : "—"}
            </div>
            <p className="text-caption text-surface-500 mt-1">1d chg: {formatNumber(latestExt?.vix_chg1, 2)}</p>
          </div>

          <div className="card-elevated p-4">
            <div className="flex items-center justify-between mb-1">
              <span className="text-caption font-semibold text-surface-500 uppercase">US 10-Year Yield (US10Y)</span>
            </div>
            <div className="text-lg font-mono font-bold text-foreground">
              {latestExt?.us10y_level !== undefined ? `${formatNumber(latestExt?.us10y_level, 2)}%` : "—"}
            </div>
            <p className="text-caption text-surface-500 mt-1">1d bps: {formatNumber(latestExt?.us10y_chg1, 1)}</p>
          </div>

          <div className="card-elevated p-4">
            <div className="flex items-center justify-between mb-1">
              <span className="text-caption font-semibold text-surface-500 uppercase">S&P 500 Index (SPX)</span>
            </div>
            <div className="text-lg font-mono font-bold text-foreground">
              {latestExt?.spx_ret1 !== undefined ? formatPercent(latestExt?.spx_ret1, 2) : "—"}
            </div>
            <p className="text-caption text-surface-500 mt-1">5d ret: {formatPercent(latestExt?.spx_ret5, 2)}</p>
          </div>

          <div className="card-elevated p-4">
            <div className="flex items-center justify-between mb-1">
              <span className="text-caption font-semibold text-surface-500 uppercase">Gold / Silver Ratio</span>
            </div>
            <div className="text-lg font-mono font-bold text-foreground">
              {latestExt?.gold_silver_ratio !== undefined ? formatNumber(latestExt?.gold_silver_ratio, 2) : "—"}
            </div>
            <p className="text-caption text-surface-500 mt-1">Silver 1d: {formatPercent(latestExt?.silver_ret1, 2)}</p>
          </div>
        </div>

        <div className="mt-4 p-3.5 rounded-lg bg-elevated/60 border border-subtle text-caption text-surface-500">
          <strong className="text-surface-400">Research Note:</strong> Empirical walk-forward testing demonstrated that incorporating these external indicators (Experiment B) yielded zero statistically significant predictive improvement over pure technical price features (Experiment A).
        </div>
      </SectionCard>
    </div>
  );
}
