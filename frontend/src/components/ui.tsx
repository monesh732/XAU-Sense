import React from "react";
import { cn } from "@/lib/utils";

/* ================================================================
   Skeleton
   ================================================================ */
export function Skeleton({ className }: { className?: string }) {
  return (
    <div className={cn("skeleton", className)} />
  );
}

/* ================================================================
   MetricCard
   ================================================================ */
export function MetricCard({
  title,
  value,
  subtitle,
  trend,
  icon,
  className,
}: {
  title: string;
  value: string | number;
  subtitle?: string;
  icon?: React.ReactNode;
  trend?: { label: string; value: number; positive: boolean };
  variant?: "default" | "buy" | "sell" | "hold" | "warning" | "gold";
  className?: string;
}) {
  const trendColor = trend?.positive ? "text-emerald-400" : trend ? "text-red-400" : "text-surface-500";

  return (
    <div className={cn("card p-4 lg:p-5", className)}>
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="text-caption text-surface-500 font-medium mb-1 truncate">{title}</p>
          <div className="text-metric-md font-mono text-foreground tabular-nums">{value}</div>
          {subtitle && <p className="text-caption text-surface-500 mt-1">{subtitle}</p>}
        </div>
        <div className="flex flex-col items-end gap-1 shrink-0">
          {icon && <div className="text-surface-500">{icon}</div>}
          {trend && (
            <div className={`flex items-center gap-1 ${trendColor} text-caption font-medium`}>
              {trend.positive ? "↑" : "↓"} {Math.abs(trend.value).toFixed(2)}%
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

/* ================================================================
   SignalBadge
   ================================================================ */
export function SignalBadge({ decision, size = "md" }: { decision: string; size?: "sm" | "md" | "lg" }) {
  const variants: Record<string, string> = {
    BUY: "signal-badge-buy",
    SELL: "signal-badge-sell",
    HOLD: "signal-badge-hold",
  };
  const sizeClasses = {
    sm: "text-[10px] px-2 py-0.5",
    md: "text-xs px-3 py-1",
    lg: "text-sm px-4 py-1.5",
  };
  return (
    <span className={cn(variants[decision] || "signal-badge-hold", sizeClasses[size])}>
      {decision}
    </span>
  );
}

/* ================================================================
   RiskBadge
   ================================================================ */
export function RiskBadge({ state }: { state: string }) {
  const config: Record<string, { bg: string; text: string }> = {
    LOW: { bg: "bg-emerald-500/10", text: "text-emerald-400" },
    MEDIUM: { bg: "bg-yellow-500/10", text: "text-yellow-400" },
    HIGH: { bg: "bg-red-500/10", text: "text-red-400" },
  };
  const c = config[state] || config.HIGH;
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold tracking-wide ${c.bg} ${c.text} border border-current/20`}>
      {state}
    </span>
  );
}

/* ================================================================
   StatusIndicator
   ================================================================ */
export function StatusIndicator({ status }: { status: "FRESH" | "STALE" | "UNAVAILABLE" | string }) {
  const config: Record<string, { color: string; bg: string; label: string }> = {
    FRESH: { color: "text-emerald-400", bg: "bg-emerald-400", label: "Fresh" },
    STALE: { color: "text-yellow-400", bg: "bg-yellow-400", label: "Stale" },
    UNAVAILABLE: { color: "text-red-400", bg: "bg-red-400", label: "Unavailable" },
  };
  const c = config[status] || config.UNAVAILABLE;
  return (
    <span className={`flex items-center gap-1.5 px-2 py-0.5 rounded text-xs font-medium ${c.color}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${c.bg}`} />
      {c.label}
    </span>
  );
}

/* ================================================================
   PageHeader
   ================================================================ */
export function PageHeader({
  title,
  description,
  actions,
}: {
  title: string;
  description?: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3 mb-6">
      <div>
        <h1 className="text-display-sm text-foreground tracking-tight">{title}</h1>
        {description && <p className="text-body-sm text-surface-500 mt-1">{description}</p>}
      </div>
      {actions && <div className="flex items-center gap-2 shrink-0">{actions}</div>}
    </div>
  );
}

/* ================================================================
   SectionCard
   ================================================================ */
export function SectionCard({
  children,
  className,
  title,
  subtitle,
  actions,
  noPadding,
}: {
  children: React.ReactNode;
  className?: string;
  title?: string;
  subtitle?: string;
  actions?: React.ReactNode;
  noPadding?: boolean;
}) {
  return (
    <div className={cn("card", !noPadding && "p-5 lg:p-6", className)}>
      {(title || actions) && (
        <div className="flex items-center justify-between mb-4">
          <div>
            {title && <h2 className="text-heading-md text-foreground">{title}</h2>}
            {subtitle && <p className="text-caption text-surface-500 mt-0.5">{subtitle}</p>}
          </div>
          {actions && <div className="flex items-center gap-2">{actions}</div>}
        </div>
      )}
      {children}
    </div>
  );
}

/* ================================================================
   ErrorState
   ================================================================ */
export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="card p-8 lg:p-12 text-center">
      <div className="w-12 h-12 rounded-xl bg-red-500/10 flex items-center justify-center mx-auto mb-4">
        <svg className="w-6 h-6 text-red-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
        </svg>
      </div>
      <h3 className="text-heading-sm text-foreground mb-2">Unable to load data</h3>
      <p className="text-body-sm text-surface-500 mb-6 max-w-md mx-auto">{message}</p>
      {onRetry && (
        <button onClick={onRetry} className="btn-secondary">
          Try again
        </button>
      )}
    </div>
  );
}

/* ================================================================
   EmptyState
   ================================================================ */
export function EmptyState({ title, description, icon }: { title: string; description?: string; icon?: React.ReactNode }) {
  return (
    <div className="card p-12 text-center">
      <div className="w-14 h-14 rounded-xl bg-surface-100 flex items-center justify-center mx-auto mb-4 text-surface-500">
        {icon || (
          <svg className="w-7 h-7" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z" />
          </svg>
        )}
      </div>
      <h3 className="text-heading-sm text-foreground mb-1">{title}</h3>
      {description && <p className="text-body-sm text-surface-500">{description}</p>}
    </div>
  );
}

/* ================================================================
   LoadingPage
   ================================================================ */
export function LoadingPage() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[400px]">
      <div className="w-8 h-8 border-2 border-gold-500/30 border-t-gold-500 rounded-full animate-spin mb-3" />
      <p className="text-body-sm text-surface-500">Loading…</p>
    </div>
  );
}

/* ================================================================
   PageSkeleton
   ================================================================ */
export function PageSkeleton() {
  return (
    <div className="space-y-6 animate-fade-in">
      <div>
        <Skeleton className="h-8 w-48 mb-2" />
        <Skeleton className="h-4 w-72" />
      </div>
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        {[1,2,3,4].map(i => (
          <div key={i} className="card p-5">
            <Skeleton className="h-3 w-20 mb-2" />
            <Skeleton className="h-7 w-28" />
          </div>
        ))}
      </div>
      <div className="card p-6">
        <Skeleton className="h-[300px] w-full rounded-lg" />
      </div>
    </div>
  );
}

/* ================================================================
   ErrorBoundary
   ================================================================ */
export class ErrorBoundary extends React.Component<
  { children: React.ReactNode; fallback?: React.ReactNode },
  { hasError: boolean; error: Error | null }
> {
  constructor(props: { children: React.ReactNode; fallback?: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo) {
    console.error("ErrorBoundary caught:", error, errorInfo.componentStack);
  }

  render() {
    if (this.state.hasError) {
      if (this.props.fallback) return this.props.fallback;
      return (
        <div className="card p-8 text-center">
          <div className="w-10 h-10 rounded-xl bg-red-500/10 flex items-center justify-center mx-auto mb-3">
            <svg className="w-5 h-5 text-red-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
            </svg>
          </div>
          <h3 className="text-heading-sm text-foreground mb-1">Component Error</h3>
          <p className="text-body-sm text-surface-500">{this.state.error?.message || "An unexpected error occurred"}</p>
        </div>
      );
    }
    return this.props.children;
  }
}

/* ================================================================
   Tabs component
   ================================================================ */
export function Tabs({
  tabs,
  active,
  onChange,
}: {
  tabs: Array<{ key: string; label: string; count?: number }>;
  active: string;
  onChange: (key: string) => void;
}) {
  return (
    <div className="flex items-center gap-1 p-1 rounded-lg bg-elevated border border-subtle">
      {tabs.map((tab) => (
        <button
          key={tab.key}
          onClick={() => onChange(tab.key)}
          className={cn(
            "px-3 py-1.5 rounded-md text-sm font-medium transition-all duration-150",
            active === tab.key
              ? "bg-gold-500 text-charcoal-950 font-bold"
              : "text-surface-500 hover:text-slate-200 hover:bg-white/[0.04]"
          )}
        >
          {tab.label}
          {tab.count !== undefined && (
            <span className="ml-1.5 text-[10px] opacity-70">({tab.count})</span>
          )}
        </button>
      ))}
    </div>
  );
}

/* ================================================================
   DataTable
   ================================================================ */
export function DataTable({
  columns,
  data,
  pageSize = 20,
  className,
}: {
  columns: Array<{ key: string; label: string; align?: 'left' | 'right' | 'center'; render?: (val: any, row: any) => React.ReactNode }>;
  data: any[];
  pageSize?: number;
  className?: string;
}) {
  const [page, setPage] = React.useState(0);
  const totalPages = Math.ceil(data.length / pageSize);
  const pageData = data.slice(page * pageSize, (page + 1) * pageSize);

  return (
    <div className={className}>
      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-subtle">
              {columns.map((col) => (
                <th
                  key={col.key}
                  className={cn(
                    "pb-3 text-caption font-semibold text-surface-500 uppercase tracking-wider",
                    col.align === 'right' && 'text-right',
                    col.align === 'center' && 'text-center'
                  )}
                >
                  {col.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {pageData.map((row, i) => (
              <tr key={i} className="border-b border-subtle/50 hover:bg-white/[0.02] transition-colors">
                {columns.map((col) => (
                  <td
                    key={col.key}
                    className={cn(
                      "py-2.5 text-body-sm",
                      col.align === 'right' && 'text-right',
                      col.align === 'center' && 'text-center'
                    )}
                  >
                    {col.render ? col.render(row[col.key], row) : (
                      <span className="text-surface-400">{row[col.key] ?? '—'}</span>
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {totalPages > 1 && (
        <div className="flex items-center justify-between mt-3 pt-3 border-t border-subtle/50">
          <span className="text-caption text-surface-500">
            {page * pageSize + 1}–{Math.min((page + 1) * pageSize, data.length)} of {data.length}
          </span>
          <div className="flex items-center gap-1">
            <button
              onClick={() => setPage(Math.max(0, page - 1))}
              disabled={page === 0}
              className="btn-ghost text-xs px-2 py-1 disabled:opacity-30"
            >
              Previous
            </button>
            <button
              onClick={() => setPage(Math.min(totalPages - 1, page + 1))}
              disabled={page >= totalPages - 1}
              className="btn-ghost text-xs px-2 py-1 disabled:opacity-30"
            >
              Next
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
