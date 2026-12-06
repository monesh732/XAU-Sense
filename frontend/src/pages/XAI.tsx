import { PageHeader } from "@/components/ui";
import { Info } from "lucide-react";

export function XAIPage() {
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
            <strong className="text-foreground">Future Work:</strong> Explainable AI is planned as future work after the Risk Layer.
          </div>
        </div>
      </div>
    </div>
  );
}
