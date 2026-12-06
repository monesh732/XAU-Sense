import { useEffect, useState, useCallback } from "react";
import { api } from "@/api";
import { PageHeader, SectionCard, MetricCard, ErrorState, PageSkeleton, Tabs, DataTable } from "@/components/ui";
import { formatPercent, formatNumber } from "@/lib/utils";
import { BarChart3, AlertOctagon, Layers, Award } from "lucide-react";

export function ModelComparisonPage() {
  const [metrics, setMetrics] = useState<any[]>([]);
  const [foldsA, setFoldsA] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"oos" | "folds">("oos");
  const [expFilter, setExpFilter] = useState<"ALL" | "A" | "B">("ALL");

  const loadData = useCallback(async () => {
    try {
      setError(null);
      const [m, fa] = await Promise.all([
        api.researchMetrics(),
        api.foldDetails("A"),
      ]);
      setMetrics(m || []);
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
    { key: "precision", label: "Precision", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "recall", label: "Recall", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "f1", label: "F1 Score", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "roc_auc", label: "ROC-AUC", align: "right" as const, render: (v: number) => <span className="font-mono text-foreground">{formatNumber(v, 3)}</span> },
    { key: "n_samples", label: "OOS Samples", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-400">{v}</span> },
  ];

  const foldColumns = [
    { key: "fold", label: "Fold #", render: (v: number) => <span className="font-mono font-bold text-foreground">Fold {v + 1}</span> },
    { key: "test_start", label: "Test Window", render: (_: any, r: any) => <span className="font-mono text-caption text-surface-400">{r.test_start} → {r.test_end}</span> },
    { key: "test_accuracy", label: "Test Acc.", align: "right" as const, render: (v: number) => <span className="font-mono text-foreground font-semibold">{formatPercent(v)}</span> },
    { key: "test_balanced_accuracy", label: "Balanced Acc.", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "test_precision", label: "Precision", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "test_recall", label: "Recall", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
    { key: "test_f1", label: "F1 Score", align: "right" as const, render: (v: number) => <span className="font-mono text-surface-300">{formatPercent(v)}</span> },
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

      <SectionCard
        title="Comparative Empirical Benchmarks"
        subtitle="Walk-forward OOS test folds and fold-level validation results"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Tabs
              tabs={[
                { key: "oos", label: "OOS Test Folds (582 Samples)" },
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
