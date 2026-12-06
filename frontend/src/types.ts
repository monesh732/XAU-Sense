/**
 * Frontend Type Definitions — XAU Sense Financial Intelligence
 * ==========================================================
 * TypeScript interfaces mirroring FastAPI backend response schemas
 * and research data models.
 */

/** Comprehensive inference response schema returned by /signal/latest */
export interface SignalResponse {
  signal_id: string;
  symbol: string;
  timeframe: string;
  prediction_timestamp_utc: string;
  model_version: string;
  feature_experiment: string;
  p_up: number;
  p_down: number;
  predicted_direction: "UP" | "DOWN";
  current_realized_volatility: number;
  vol_annualized: number;
  risk_state: "LOW" | "MEDIUM" | "HIGH";
  confidence_threshold: number;
  risk_threshold_lo: number;
  risk_threshold_hi: number;
  final_decision: "BUY" | "SELL" | "HOLD";
  exposure_multiplier: number;
  recommended_position_size: number;
  estimated_risk_amount: number;
  decision_reason: string;
  expected_entry_session: string;
  expected_exit_session: string;
  data_freshness: "FRESH" | "STALE" | "UNAVAILABLE";
  research_status: string;
  execution_authorized: boolean;
  execution_allowed: boolean;
  feature_count: number;
  feature_schema_hash: string | null;
  artifact_version: string | null;
  data_as_of: string | null;
  logs: string[];
}

/** Deployment model configuration and frozen thresholds returned by /model/info */
export interface ModelInfo {
  model_version: string;
  artifact_version: string;
  feature_experiment: string;
  feature_count: number;
  confidence_threshold: number;
  risk_gating_enabled: boolean;
  execution_authorized: boolean;
  risk_threshold_lo: number;
  risk_threshold_hi: number;
}

/** Backend health and artifact path verification returned by /health */
export interface HealthResponse {
  status: string;
  artifact_dir: string;
}

/** Volatility risk engine parameters returned by /risk/status */
export interface RiskStatus {
  risk_state: string | null;
  vol_20: number | null;
  threshold_lo: number;
  threshold_hi: number;
  exposure_multipliers: Record<string, number>;
  frozen: boolean;
}

/** Model evaluation performance metrics from out-of-sample folds */
export interface ModelMetric {
  experiment: string;
  model: string;
  accuracy: number;
  balanced_accuracy: number;
  precision: number;
  recall: number;
  roc_auc: number;
  f1: number;
  n_samples: number;
}

/** OHLCV market price candlestick record for charting */
export interface OHLCPoint {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  tick_volume?: number;
  spread?: number;
  real_volume?: number;
}

/** Out-of-sample directional prediction record */
export interface PredictionRow {
  date: string;
  experiment: string;
  model: string;
  y_true: number;
  y_pred: number;
  y_prob: number;
}

/** Individual trade record executed in backtesting simulation */
export interface TradeRow {
  signal_date: string;
  entry_date: string;
  exit_date: string;
  direction: "BUY" | "SELL";
  lots: number;
  entry_price: number;
  exit_price: number;
  gross_pnl: number;
  cost: number;
  net_pnl: number;
  pnl_pct: number;
  risk_state: string;
  rejected: boolean;
  reject_reason: string;
}

/** Cumulative equity balance curve point */
export interface EquityPoint {
  date: string;
  equity: number;
}

/** Daily account snapshot for open positions and margin */
export interface DailyAccount {
  date: string;
  balance: number;
  equity: number;
  n_open_positions: number;
}

/** Summary statistics comparing prediction-only and risk-aware strategies */
export interface BacktestSummary {
  strategy_comparison: Array<{
    strategy: string;
    cumulative_return: number;
    annualized_return: number;
    sharpe_ratio: number;
    sortino_ratio: number;
    max_drawdown: number;
    realized_volatility: number;
    net_return: number;
    n_trades: number;
    n_buy: number;
    n_sell: number;
    win_rate: number;
    profit_factor: number;
    avg_trade_return: number;
    total_transaction_costs: number;
    signals_rejected_by_risk: number;
    n_hold_signals: number;
  }>;
  risk_thresholds: { lo: number; hi: number };
  config: { initial_capital: number; confidence_threshold: number; cost_scenario: string; n_days: number };
}

/** Walk-forward fold boundaries, partitions, and metrics */
export interface FoldDetail {
  fold: number;
  n_train: number;
  n_val: number;
  n_test: number;
  train_start: string;
  train_end: string;
  val_start: string;
  val_end: string;
  test_start: string;
  test_end: string;
  val_accuracy: number;
  val_balanced_accuracy: number;
  val_roc_auc: number;
  val_log_loss: number;
  val_brier: number;
  val_precision: number;
  val_recall: number;
  val_f1: number;
  test_accuracy: number;
  test_balanced_accuracy: number;
  test_roc_auc: number;
  test_log_loss: number;
  test_brier: number;
  test_precision: number;
  test_recall: number;
  test_f1: number;
}

/** Global feature importance entry */
export interface FeatureImportanceRow {
  feature: string;
  importance: number;
}

/** SHAP interpretability metadata linking to summary reports and static plot images */
export interface ShapInfo {
  csv: Record<string, string>;
  images: string[];
}

/** Ablation study data records across indicator subsets and risk policies */
export interface AblationResult {
  [key: string]: any[];
}

/** Trade frequency and exposure distribution across volatility states */
export interface RiskStateRow {
  strategy: string;
  LOW: number;
  MEDIUM: number;
  HIGH: number;
}

/** Transaction cost impact matrix under varying spread and slippage conditions */
export interface CostSensitivityRow {
  scenario: string;
  cost_per_lot: number;
  total_lots: number;
  n_trades: number;
  gross_pnl: number;
  total_costs: number;
  net_pnl: number;
  strategy: string;
}

/** Fresh holdout evaluation benchmark on un-re-trained 2026 data */
export interface FreshHoldoutRow {
  experiment: string;
  model: string;
  accuracy: number;
  balanced_accuracy: number;
  roc_auc: number;
  f1: number;
  n_samples: number;
}
