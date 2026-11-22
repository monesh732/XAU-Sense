import { useEffect, useState, useCallback } from "react";
import { api } from "@/api";
import { PageHeader, SectionCard, MetricCard, ErrorState, PageSkeleton, Tabs, DataTable } from "@/components/ui";
import { formatPercent, formatNumber } from "@/lib/utils";
import { BarChart3, AlertOctagon, Layers, Award } from "lucide-react";

export function ModelComparisonPage() {
  const [metrics, setMetrics] = useState<any[]>([]);
  const [holdout, setHoldout] = useState<any[]>([]);
  const [foldsA, setFoldsA] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"oos" | "holdout" | "folds">("oos");
  const [expFilter, setExpFilter] = useState<"ALL" | "A" | "B">("ALL");

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [m, h, fa] = await Promise.all([
        api.researchMetrics(),
        api.freshHoldout(),
        api.foldDetails("A"),
      ]);
      setMetrics(m || []);
      setHoldout(h || []);
      setFoldsA(fa || []);
    } catch (e: any) {
      setError(e.message || "Failed to load model comparison benchmarks");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) return <PageSkeleton />;
  if (error && !metrics.length) return <ErrorState message={error} onRetry={loadData} />;

  const filteredMetrics = metrics.filter(m => expFilter === "ALL" || m.experiment === expFilter);

  const oosColumns = [
    { key: "experiment", label: "Experiment", render: (v: string) => <span className="font-semibold text-foreground">Exp {v}</span> },
    { key: "model", label: "Model Architecture", render: (v: string) => <span className="uppercase font-mono text-caption px-2 py-0.5 rounded bg-elevated text-gold-400 font-semibold">{v}</span> },
    { key: "accuracy", label: "Accuracy", align: "right" as const, render: (v: number) => <span className="font-mono text-foreground font-semibold">{formatPercent(v)}</span> },
    { key: "balanced_accuracy", label: "Balanced Acc.", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "roc_auc", label: "ROC-AUC", align: "right" as const, render: (v: number) => <span className="font-mono text-foreground">{formatNumber(v, 3)}</span> },
    { key: "f1", label: "Macro F1", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "n_samples", label: "OOS Samples", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-400">{v}</span> },
  ];

  const holdoutColumns = [
    { key: "experiment", label: "Experiment", render: (v: string) => <span className="font-semibold text-foreground">Exp {v}</span> },
    { key: "model", label: "Model Architecture", render: (v: string) => <span className="uppercase font-mono text-caption px-2 py-0.5 rounded bg-elevated text-gold-400 font-semibold">{v}</span> },
    { key: "accuracy", label: "Accuracy", align: "right" as const, render: (v: number) => <span className="font-mono text-red-400 font-semibold">{formatPercent(v)}</span> },
    { key: "balanced_accuracy", label: "Balanced Acc.", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "roc_auc", label: "ROC-AUC", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatNumber(v, 3)}</span> },
    { key: "f1", label: "Macro F1", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "n_test", label: "Holdout Samples", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-400">{v || 188}</span> },
  ];

  const foldColumns = [
    { key: "fold", label: "Fold #", render: (v: number) => <span className="font-mono font-bold text-foreground">Fold {v + 1}</span> },
    { key: "test_start", label: "Test Window", render: (_: any, r: any) => <span className="font-mono text-caption text-surface-400">{r.test_start} → {r.test_end}</span> },
    { key: "test_accuracy", label: "Test Acc.", align: "right" as const, render: (v: number) => <span className="font-mono text-foreground font-semibold">{formatPercent(v)}</span> },
    { key: "test_balanced_accuracy", label: "Balanced Acc.", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "test_roc_auc", label: "Test AUC", align: "right" as const, render: (v: number) => <span className="font-mono text-foreground">{formatNumber(v, 3)}</span> },
    { key: "val_roc_auc", label: "Val AUC", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-400">{formatNumber(v, 3)}</span> },
    { key: "n_test", label: "Bars", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-400">{v}</span> },
  ];

  return (
    <div className="space-y-6 animate-fade-in">
      <PageHeader
        title="Model Comparison & Evaluation Matrix"
        description="Rigorous walk-forward validation and out-of-sample benchmark comparison across Logistic Regression, Random Forest, and XGBoost"
      />

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 lg:gap-4">
        <MetricCard
          title="Majority Class Baseline"
          value="~60.1%"
          subtitle="Empirical D1 UP frequency"
          icon={<BarChart3 size={16} />}
        />
        <MetricCard
          title="Top Walk-Forward Model"
          value="Random Forest v1.0"
          subtitle="Selected by validation ROC-AUC"
          icon={<Award size={16} />}
        />
        <MetricCard
          title="Average Balanced Acc."
          value="~50.2%"
          subtitle="Across all tested architectures"
          icon={<Layers size={16} />}
        />
        <MetricCard
          title="Statistical Significance"
          value="No Edge Found"
          subtitle="Null hypothesis unrejected (p > 0.05)"
          icon={<AlertOctagon size={16} className="text-yellow-400" />}
        />
      </div>

      <div className="card p-5 border-l-4 border-l-gold-500 bg-gold-500/[0.04]">
        <h3 className="text-heading-sm text-gold-400 font-semibold mb-2 flex items-center gap-2">
          <AlertOctagon size={16} />
          Key Scientific Conclusions (Approved FYP Scope)
        </h3>
        <ul className="space-y-2 text-body-sm text-surface-300">
          <li className="flex items-start gap-2">
            <span className="w-1.5 h-1.5 rounded-full bg-gold-400 mt-2 shrink-0" />
            <span><strong>No Persistent Predictive Edge:</strong> While raw directional accuracy hovers near ~60%, balanced accuracy collapses to ~50% and ROC-AUC is constrained to ~0.50–0.54, matching majority class assignment behavior.</span>
          </li>
          <li className="flex items-start gap-2">
            <span className="w-1.5 h-1.5 rounded-full bg-gold-400 mt-2 shrink-0" />
            <span><strong>Intermarket Macro Neutrality (Experiment B):</strong> Adding 14 external features (DXY, VIX, US10Y, SPX, Silver) did not improve out-of-sample performance over pure price features (Experiment A).</span>
          </li>
          <li className="flex items-start gap-2">
            <span className="w-1.5 h-1.5 rounded-full bg-gold-400 mt-2 shrink-0" />
            <span><strong>Strict Leakage Prevention:</strong> Models were selected based on validation fold ROC-AUC, never test sets. All feature scaling and indicators were strictly calculated within historical training folds.</span>
          </li>
        </ul>
      </div>

      <SectionCard
        title="Comparative Empirical Benchmarks"
        subtitle="Walk-forward OOS test folds vs. completely unobserved 2026 fresh holdout"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Tabs
              tabs={[
                { key: "oos", label: "OOS Test Folds (582 Samples)" },
                { key: "holdout", label: "Fresh 2026 Holdout" },
                { key: "folds", label: "Walk-Forward Folds" },
              ]}
              active={activeTab}
              onChange={(k) => setActiveTab(k as any)}
            />
            {activeTab === "oos" && (
              <div className="flex items-center gap-1 bg-elevated p-1 rounded-lg border border-subtle">
                {(["ALL", "A", "B"] as const).map((exp) => (
                  <button
                    key={exp}
                    onClick={() => setExpFilter(exp)}
                    className={`px-2.5 py-1 rounded text-xs font-medium transition-colors ${
                      expFilter === exp ? "bg-gold-500 text-charcoal-950 font-bold" : "text-surface-500 hover:text-foreground"
                    }`}
                  >
                    {exp === "ALL" ? "All Experiments" : `Exp ${exp}`}
                  </button>
                ))}
              </div>
            )}
          </div>
        }
      >
        {activeTab === "oos" && (
          <DataTable columns={oosColumns} data={filteredMetrics} pageSize={10} />
        )}

        {activeTab === "holdout" && (
          <div>
            <div className="mb-4 p-3 rounded-lg bg-red-500/10 border border-red-500/20 text-caption text-red-300">
              <strong>Unseen 2026 Evaluation:</strong> Evaluated on 188 fresh daily bars untouched during development. All models fell to 44%–46% accuracy (ROC-AUC ~0.43–0.46), empirically verifying that historical correlation did not generalize.
            </div>
            <DataTable columns={holdoutColumns} data={holdout} pageSize={10} />
          </div>
        )}

        {activeTab === "folds" && (
          <div className="space-y-4">
            <p className="text-body-sm text-surface-400">
              Fold-level performance for Experiment A (Random Forest v1.0). Each fold expands the training window by 194 bars while testing on the immediate next unobserved 194 bars.
            </p>
            <DataTable columns={foldColumns} data={foldsA} pageSize={10} />
          </div>
        )}
      </SectionCard>
    </div>
  );
}
