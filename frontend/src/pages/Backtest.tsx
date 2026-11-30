import { useEffect, useState, useCallback, useMemo } from "react";
import { api } from "@/api";
import { PageHeader, SectionCard, MetricCard, ErrorState, PageSkeleton, Tabs, DataTable } from "@/components/ui";
import { formatPercent, formatNumber, formatCurrency, formatDate } from "@/lib/utils";
import { TrendingUp, Download, ShieldCheck, Activity, AlertTriangle, ArrowUpRight, ArrowDownRight } from "lucide-react";
import { LineChart } from "@/components/charts";

export function BacktestPage() {
  const [summary, setSummary] = useState<any>(null);
  const [trades, setTrades] = useState<any[]>([]);
  const [equity, setEquity] = useState<any[]>([]);
  const [costSensitivity, setCostSensitivity] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [strategy, setStrategy] = useState<"risk_aware" | "prediction_only">("risk_aware");
  const [tradeFilter, setTradeFilter] = useState<"ALL" | "BUY" | "SELL" | "REJECTED">("ALL");

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [s, t, e, c] = await Promise.all([
        api.backtestSummary(),
        api.trades(strategy),
        api.equity(strategy),
        api.costSensitivity(),
      ]);
      setSummary(s);
      setTrades(t || []);
      setEquity(e || []);
      setCostSensitivity(c || []);
    } catch (err: any) {
      setError(err.message || "Failed to load backtest telemetry");
    } finally {
      setLoading(false);
    }
  }, [strategy]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleExportTradesCSV = () => {
    if (!trades.length) return;
    const headers = ["signal_date", "entry_date", "exit_date", "direction", "lots", "entry_price", "exit_price", "gross_pnl", "cost", "net_pnl", "pnl_pct", "risk_state", "rejected", "reject_reason"];
    const rows = trades.map((t) => [
      t.signal_date,
      t.entry_date,
      t.exit_date,
      t.direction,
      t.lots,
      t.entry_price,
      t.exit_price,
      t.gross_pnl,
      t.cost,
      t.net_pnl,
      t.pnl_pct,
      t.risk_state,
      t.rejected ? 1 : 0,
      t.reject_reason || "",
    ]);
    const csvContent = "data:text/csv;charset=utf-8," + [headers.join(","), ...rows.map(r => r.join(","))].join("\n");
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `xau_sense_trades_${strategy}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const po = summary?.strategy_comparison?.find((s: any) => s.strategy === "prediction_only");
  const ra = summary?.strategy_comparison?.find((s: any) => s.strategy === "risk_aware");
  const activeMetrics = strategy === "risk_aware" ? ra : po;

  const filteredTrades = useMemo(() => {
    return trades.filter((t) => {
      if (tradeFilter === "BUY" && t.direction !== "BUY") return false;
      if (tradeFilter === "SELL" && t.direction !== "SELL") return false;
      if (tradeFilter === "REJECTED" && !t.rejected) return false;
      return true;
    });
  }, [trades, tradeFilter]);

  if (loading) return <PageSkeleton />;
  if (error && !summary) return <ErrorState message={error} onRetry={loadData} />;

  const comparisonRows = [
    { label: "Cumulative Net Return", po: po?.cumulative_return, ra: ra?.cumulative_return, fmt: (v: number) => formatPercent(v) },
    { label: "Annualized Return", po: po?.annualized_return, ra: ra?.annualized_return, fmt: (v: number) => formatPercent(v) },
    { label: "Sharpe Ratio (Rf=0)", po: po?.sharpe_ratio, ra: ra?.sharpe_ratio, fmt: (v: number) => formatNumber(v, 2) },
    { label: "Sortino Ratio", po: po?.sortino_ratio, ra: ra?.sortino_ratio, fmt: (v: number) => formatNumber(v, 2) },
    { label: "Maximum Drawdown", po: po?.max_drawdown, ra: ra?.max_drawdown, fmt: (v: number) => formatPercent(v) },
    { label: "Realized Daily Volatility", po: po?.realized_volatility, ra: ra?.realized_volatility, fmt: (v: number) => formatPercent(v) },
    { label: "Win Rate", po: po?.win_rate, ra: ra?.win_rate, fmt: (v: number) => formatPercent(v) },
    { label: "Profit Factor", po: po?.profit_factor, ra: ra?.profit_factor, fmt: (v: number) => formatNumber(v, 2) },
    { label: "Total Completed Trades", po: po?.n_trades, ra: ra?.n_trades, fmt: (v: number) => v.toString() },
    { label: "Total Transaction Friction", po: po?.total_transaction_costs, ra: ra?.total_transaction_costs, fmt: (v: number) => formatCurrency(v) },
  ];

  const tradeColumns = [
    { key: "signal_date", label: "Signal Date", render: (v: string) => <span className="font-mono text-surface-300">{formatDate(v)}</span> },
    { key: "entry_date", label: "Entry", render: (v: string) => <span className="font-mono text-caption text-surface-400">{formatDate(v)}</span> },
    { key: "exit_date", label: "Exit", render: (v: string) => <span className="font-mono text-caption text-surface-400">{formatDate(v)}</span> },
    {
      key: "direction",
      label: "Dir",
      render: (v: string) => (
        <span className={`inline-flex items-center gap-0.5 px-2 py-0.5 rounded text-[11px] font-bold ${v === 'BUY' ? 'bg-emerald-500/10 text-emerald-400' : 'bg-red-500/10 text-red-400'}`}>
          {v === 'BUY' ? <ArrowUpRight size={12} /> : <ArrowDownRight size={12} />}
          {v}
        </span>
      ),
    },
    { key: "lots", label: "Lots", align: "right" as const, render: (v: number) => <span className="font-mono text-foreground font-semibold">{formatNumber(v, 2)}</span> },
    {
      key: "net_pnl",
      label: "Net P&L",
      align: "right" as const,
      render: (v: number) => (
        <span className={`font-mono font-bold ${v >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
          {v >= 0 ? '+' : ''}{formatCurrency(v)}
        </span>
      ),
    },
    {
      key: "pnl_pct",
      label: "Return",
      align: "right" as const,
      render: (v: number) => (
        <span className={`font-mono text-caption ${v >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
          {v >= 0 ? '+' : ''}{formatPercent(v, 2)}
        </span>
      ),
    },
    {
      key: "risk_state",
      label: "Regime",
      render: (v: string) => (
        <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${v === 'LOW' ? 'bg-emerald-500/10 text-emerald-400' : v === 'MEDIUM' ? 'bg-yellow-500/10 text-yellow-400' : 'bg-red-500/10 text-red-400'}`}>
          {v}
        </span>
      ),
    },
    {
      key: "rejected",
      label: "Executed?",
      align: "center" as const,
      render: (v: boolean, r: any) => (
        <span className={`text-xs font-semibold ${v ? 'text-red-400' : 'text-emerald-400'}`} title={r.reject_reason || undefined}>
          {v ? "REJECTED" : "FILLED"}
        </span>
      ),
    },
  ];

  const sensitivityColumns = [
    { key: "strategy", label: "Strategy", render: (v: string) => <span className="font-semibold text-foreground">{v}</span> },
    { key: "scenario", label: "Cost Scenario", render: (v: string) => <span className="text-surface-300">{v}</span> },
    { key: "cost_per_lot", label: "Fee/Lot", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-400">${v}</span> },
    { key: "total_costs", label: "Total Friction", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatCurrency(v)}</span> },
    {
      key: "net_pnl",
      label: "Net Account P&L",
      align: "right" as const,
      render: (v: number) => (
        <span className={`font-mono font-bold ${v >= 0 ? 'text-emerald-400' : 'text-red-400'}`}>
          {v >= 0 ? '+' : ''}{formatCurrency(v)}
        </span>
      ),
    },
  ];

  return (
    <div className="space-y-6 animate-fade-in">
      <PageHeader
        title="Strategy Backtesting & Execution Performance"
        description="Head-to-head comparison between raw Model Direction versus Volatility-Gated Risk-Aware Execution across 582 out-of-sample trading sessions"
        actions={
          <div className="flex items-center gap-2">
            <Tabs
              tabs={[
                { key: "risk_aware", label: "Risk-Aware Policy" },
                { key: "prediction_only", label: "Prediction-Only" },
              ]}
              active={strategy}
              onChange={(k) => setStrategy(k as any)}
            />
          </div>
        }
      />

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 lg:gap-4">
        <MetricCard
          title="Cumulative Net Return"
          value={activeMetrics ? formatPercent(activeMetrics.cumulative_return) : "—"}
          subtitle={`Annualized: ${formatPercent(activeMetrics?.annualized_return)}`}
          icon={<TrendingUp size={16} />}
        />
        <MetricCard
          title="Sharpe Ratio (Rf=0)"
          value={activeMetrics ? formatNumber(activeMetrics.sharpe_ratio, 2) : "—"}
          subtitle={`Sortino: ${formatNumber(activeMetrics?.sortino_ratio, 2)}`}
          icon={<Activity size={16} />}
        />
        <MetricCard
          title="Maximum Drawdown"
          value={activeMetrics ? formatPercent(activeMetrics.max_drawdown) : "—"}
          subtitle={strategy === "risk_aware" ? "Reduced from 87.0% (PO)" : "Unconstrained drawdown"}
          icon={<AlertTriangle size={16} className="text-red-400" />}
        />
        <MetricCard
          title="Trade Count"
          value={activeMetrics ? activeMetrics.n_trades : "—"}
          subtitle={`Win Rate: ${formatPercent(activeMetrics?.win_rate)}`}
          icon={<ShieldCheck size={16} />}
        />
      </div>

      <SectionCard
        title={`Equity Curve — ${strategy === 'risk_aware' ? 'Risk-Aware Strategy' : 'Prediction-Only Strategy'}`}
        subtitle="Simulated account equity starting from $10,000 initial capital"
        actions={<span className="font-mono text-caption text-surface-500">Initial: $10,000.00</span>}
      >
        <div className="min-h-[360px] p-2">
          <LineChart
            data={equity.map(d => ({ date: d.date, value: d.equity }))}
            height={360}
            areaChart={true}
            color={strategy === 'risk_aware' ? '#D6B56A' : '#60A5FA'}
          />
        </div>
      </SectionCard>

      <SectionCard
        title="Policy Trade-Off Matrix"
        subtitle="Detailed ablation comparison showing the impact of the volatility risk gating layer"
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-subtle">
                <th className="pb-3 text-caption font-semibold text-surface-500 uppercase">Performance Metric</th>
                <th className="pb-3 text-caption font-semibold text-surface-500 uppercase text-right">Prediction-Only</th>
                <th className="pb-3 text-caption font-semibold text-surface-500 uppercase text-right">Risk-Aware (XAU SENSE)</th>
                <th className="pb-3 text-caption font-semibold text-surface-500 uppercase text-right">Observed Impact</th>
              </tr>
            </thead>
            <tbody>
              {comparisonRows.map((r) => {
                const poVal = r.po !== undefined ? r.fmt(r.po) : "—";
                const raVal = r.ra !== undefined ? r.fmt(r.ra) : "—";
                return (
                  <tr key={r.label} className="border-b border-subtle/40 hover:bg-white/[0.02] transition-colors">
                    <td className="py-2.5 text-body-sm font-medium text-foreground">{r.label}</td>
                    <td className="py-2.5 text-body-sm font-mono text-surface-400 text-right">{poVal}</td>
                    <td className="py-2.5 text-body-sm font-mono text-foreground font-bold text-right">{raVal}</td>
                    <td className="py-2.5 text-caption font-mono text-surface-500 text-right">
                      {r.label === "Maximum Drawdown" ? "Drawdown reduced by ~10 pp" : r.label === "Cumulative Net Return" ? "Lower return due to position gating" : "Defensive constraint active"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="mt-4 p-3.5 rounded-lg bg-elevated/80 border border-subtle text-caption text-surface-400 leading-relaxed">
          <strong className="text-foreground">Research Finding (RQ3):</strong> The risk layer successfully dampened catastrophic drawdown tail events (from 87.0% to 77.2%) and trimmed unprofitable choppy trades (from 249 to 161 trades). However, by sidelining the system during volatile uptrends, it also lowered net returns and reduced Sharpe ratio (1.18 to 0.68). This directly aligns with the academic literature on volatility gating.
        </div>
      </SectionCard>

      <SectionCard
        title="Simulated Trade Execution Log"
        subtitle="Individual positions opened at next-day session open and held across 3 trading sessions"
        actions={
          <div className="flex items-center gap-2">
            <div className="flex items-center gap-1 bg-elevated p-1 rounded-lg border border-subtle">
              {(["ALL", "BUY", "SELL", "REJECTED"] as const).map((f) => (
                <button
                  key={f}
                  onClick={() => setTradeFilter(f)}
                  className={`px-2.5 py-1 rounded text-xs font-medium transition-colors ${
                    tradeFilter === f ? "bg-gold-500 text-charcoal-950 font-bold" : "text-surface-500 hover:text-foreground"
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
            <button onClick={handleExportTradesCSV} className="btn-secondary text-xs">
              <Download size={13} />
              Export
            </button>
          </div>
        }
      >
        <DataTable columns={tradeColumns} data={filteredTrades} pageSize={15} />
      </SectionCard>

      <SectionCard
        title="Transaction Cost Sensitivity Analysis"
        subtitle="Performance impact across institutional, retail, and stressed commission/spread tiers"
      >
        <DataTable columns={sensitivityColumns} data={costSensitivity} pageSize={8} />
      </SectionCard>
    </div>
  );
}
