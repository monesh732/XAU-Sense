import { useEffect, useState, useCallback, useMemo } from "react";
import { api } from "@/api";
import {
  PageHeader, SectionCard, SignalBadge,
  ErrorState, PageSkeleton, Tabs, DataTable,
} from "@/components/ui";
import { formatPercent, formatDate, decisionColor } from "@/lib/utils";
import { Download, AlertCircle, ArrowUpRight, ArrowDownRight } from "lucide-react";

export function PredictionsPage() {
  const [signal, setSignal] = useState<any>(null);
  const [predictions, setPredictions] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [experiment, setExperiment] = useState<"A" | "B">("A");
  const [selectedModel, setSelectedModel] = useState<string>("rf");

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [s, preds] = await Promise.all([
        api.signalLatest(10000),
        api.predictions(experiment, selectedModel),
      ]);
      setSignal(s);
      setPredictions(preds || []);
    } catch (e: any) {
      setError(e.message || "Failed to load predictions");
    } finally {
      setLoading(false);
    }
  }, [experiment, selectedModel]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleExportCSV = () => {
    if (!predictions.length) return;
    const headers = ["date", "experiment", "model", "y_true", "y_pred", "y_prob", "correct"];
    const rows = predictions.map((p) => [
      p.date,
      p.experiment,
      p.model,
      p.y_true,
      p.y_pred,
      p.y_prob,
      p.y_true === p.y_pred ? 1 : 0,
    ]);
    const csvContent = "data:text/csv;charset=utf-8," + [headers.join(","), ...rows.map(r => r.join(","))].join("\n");
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `xau_sense_predictions_${experiment}_${selectedModel}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const filteredPredictions = useMemo(() => {
    return predictions.filter((p) => {
      if (selectedModel !== "ALL" && p.model !== selectedModel) return false;
      return true;
    });
  }, [predictions, selectedModel]);

  const stats = useMemo(() => {
    const total = filteredPredictions.length;
    if (!total) return { total: 0, accuracy: 0, upCount: 0, downCount: 0 };
    const correct = filteredPredictions.filter(p => p.y_pred === p.y_true).length;
    const upCount = filteredPredictions.filter(p => p.y_pred === 1).length;
    return {
      total,
      accuracy: (correct / total) * 100,
      upCount,
      downCount: total - upCount,
    };
  }, [filteredPredictions]);

  if (loading) return <PageSkeleton />;
  if (error && !predictions.length) return <ErrorState message={error} onRetry={loadData} />;

  const tableColumns = [
    { key: "date", label: "Date", render: (val: string) => <span className="font-mono text-surface-300">{formatDate(val)}</span> },
    { key: "model", label: "Model", render: (val: string) => <span className="uppercase text-caption font-semibold px-2 py-0.5 rounded bg-elevated text-surface-400">{val}</span> },
    {
      key: "y_true",
      label: "Actual Direction",
      render: (val: number) => (
        <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-semibold ${val === 1 ? 'bg-emerald-500/10 text-emerald-400' : 'bg-red-500/10 text-red-400'}`}>
          {val === 1 ? <ArrowUpRight size={12} /> : <ArrowDownRight size={12} />}
          {val === 1 ? "UP" : "DOWN"}
        </span>
      ),
    },
    {
      key: "y_pred",
      label: "Predicted Direction",
      render: (val: number) => (
        <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-semibold ${val === 1 ? 'bg-emerald-500/10 text-emerald-400' : 'bg-red-500/10 text-red-400'}`}>
          {val === 1 ? <ArrowUpRight size={12} /> : <ArrowDownRight size={12} />}
          {val === 1 ? "UP" : "DOWN"}
        </span>
      ),
    },
    { key: "y_prob", label: "Prob (UP)", align: "right" as const, render: (val: number) => <span className="font-mono text-foreground">{formatPercent(val, 2)}</span> },
    {
      key: "correct",
      label: "Result",
      align: "center" as const,
      render: (_: any, row: any) => (
        <span className={`text-xs font-bold ${row.y_pred === row.y_true ? 'text-emerald-400' : 'text-red-400'}`}>
          {row.y_pred === row.y_true ? "CORRECT" : "MISS"}
        </span>
      ),
    },
  ];

  return (
    <div className="space-y-6 animate-fade-in">
      <PageHeader
        title="AI Predictions"
        description="Frozen model inference decisions, multi-session probabilistic forecasts, and out-of-sample evaluation trails"
        actions={
          <button onClick={handleExportCSV} className="btn-secondary">
            <Download size={14} />
            Export Predictions CSV
          </button>
        }
      />

      <SectionCard title="Active Frozen Decision Engine" subtitle="Current inference for latest completed D1 candle">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mt-2">
          <div className="card-elevated p-4">
            <p className="text-caption text-surface-500 font-medium">Final Decision</p>
            <div className="flex items-center gap-2 mt-2">
              <SignalBadge decision={signal?.final_decision || "HOLD"} size="lg" />
              <span className={`text-metric-md font-mono font-bold ${decisionColor(signal?.final_decision || "HOLD")}`}>
                {signal?.final_decision || "—"}
              </span>
            </div>
            <p className="text-caption text-surface-500 mt-2">Risk Gated: {signal?.risk_state}</p>
          </div>

          <div className="card-elevated p-4">
            <p className="text-caption text-surface-500 font-medium">Direction Probabilities</p>
            <div className="space-y-2 mt-2">
              <div>
                <div className="flex justify-between text-caption">
                  <span className="text-surface-400">UP:</span>
                  <span className="font-mono text-emerald-400">{formatPercent(signal?.p_up)}</span>
                </div>
                <div className="h-1.5 rounded-full bg-surface-100 overflow-hidden mt-1">
                  <div className="h-full bg-emerald-500" style={{ width: `${(signal?.p_up || 0) * 100}%` }} />
                </div>
              </div>
              <div>
                <div className="flex justify-between text-caption">
                  <span className="text-surface-400">DOWN:</span>
                  <span className="font-mono text-red-400">{formatPercent(signal?.p_down)}</span>
                </div>
                <div className="h-1.5 rounded-full bg-surface-100 overflow-hidden mt-1">
                  <div className="h-full bg-red-500" style={{ width: `${(signal?.p_down || 0) * 100}%` }} />
                </div>
              </div>
            </div>
          </div>

          <div className="card-elevated p-4">
            <p className="text-caption text-surface-500 font-medium">Decision Telemetry</p>
            <div className="text-body-sm space-y-1.5 mt-2">
              <div className="flex justify-between">
                <span className="text-surface-500">Confidence Cutoff:</span>
                <span className="font-mono text-foreground">{formatPercent(signal?.confidence_threshold)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-surface-500">Raw Model Dir:</span>
                <span className="font-mono text-foreground font-semibold">{signal?.predicted_direction || "—"}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-surface-500">Exposure Multiplier:</span>
                <span className="font-mono text-foreground">{formatPercent(signal?.exposure_multiplier)}</span>
              </div>
            </div>
          </div>

          <div className="card-elevated p-4">
            <p className="text-caption text-surface-500 font-medium">Verification Status</p>
            <p className="text-body-sm text-surface-300 mt-2 font-mono">{signal?.decision_reason || "—"}</p>
            <p className="text-caption text-surface-500 mt-2">Entry: {signal?.expected_entry_session} · Exit: {signal?.expected_exit_session}</p>
          </div>
        </div>

        {signal?.final_decision === "HOLD" && signal?.predicted_direction && (
          <div className="mt-4 flex items-center gap-2 p-3 rounded-lg bg-elevated/80 border border-subtle text-caption text-surface-400">
            <AlertCircle size={15} className="text-yellow-400 shrink-0" />
            <span>
              Note the separation of concerns: Model predicted <strong className="text-foreground">{signal.predicted_direction}</strong> with probability {formatPercent(signal.p_up)}, but final risk engine rule imposed <strong className="text-foreground">HOLD</strong> ({signal.decision_reason}).
            </span>
          </div>
        )}
      </SectionCard>

      <SectionCard
        title="Walk-Forward Out-Of-Sample Predictions"
        subtitle="Unseen validation fold observations during rolling 5-fold cross-validation"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Tabs
              tabs={[
                { key: "A", label: "Experiment A (Tech)" },
                { key: "B", label: "Experiment B (Macro)" },
              ]}
              active={experiment}
              onChange={(k) => setExperiment(k as "A" | "B")}
            />
            <div className="flex items-center gap-1 bg-elevated p-1 rounded-lg border border-subtle">
              {["rf", "xgb", "logreg"].map((m) => (
                <button
                  key={m}
                  onClick={() => setSelectedModel(m)}
                  className={`px-2.5 py-1 rounded text-xs font-medium uppercase transition-colors ${
                    selectedModel === m ? "bg-gold-500 text-charcoal-950 font-bold" : "text-surface-500 hover:text-foreground"
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>
        }
      >
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
          <div className="card-elevated p-3">
            <span className="text-caption text-surface-500">OOS Sample Count</span>
            <div className="text-lg font-mono font-bold text-foreground mt-0.5">{stats.total}</div>
          </div>
          <div className="card-elevated p-3">
            <span className="text-caption text-surface-500">Sample Accuracy</span>
            <div className="text-lg font-mono font-bold text-foreground mt-0.5">{stats.accuracy.toFixed(1)}%</div>
          </div>
          <div className="card-elevated p-3">
            <span className="text-caption text-surface-500">UP Forecasts</span>
            <div className="text-lg font-mono font-bold text-emerald-400 mt-0.5">{stats.upCount}</div>
          </div>
          <div className="card-elevated p-3">
            <span className="text-caption text-surface-500">DOWN Forecasts</span>
            <div className="text-lg font-mono font-bold text-red-400 mt-0.5">{stats.downCount}</div>
          </div>
        </div>

        <DataTable columns={tableColumns} data={filteredPredictions} pageSize={15} />
      </SectionCard>
    </div>
  );
}
