/**
 * API Service Client — XAU Sense Financial Intelligence Frontend
 * ============================================================
 * Strongly-typed Axios client communicating with the FastAPI backend.
 * Uses Vite proxy (/api -> backend) for same-origin requests in development.
 */
import axios from "axios";
import type { AxiosInstance, AxiosError } from "axios";
import type {
  SignalResponse, ModelInfo, HealthResponse, RiskStatus,
  ModelMetric, OHLCPoint, PredictionRow, TradeRow, EquityPoint,
  DailyAccount, BacktestSummary, FoldDetail, FeatureImportanceRow,
  ShapInfo, AblationResult, RiskStateRow, CostSensitivityRow,
  FreshHoldoutRow,
} from "./types";

// Use Vite proxy (/api -> backend) for same-origin requests.
// Falls back to direct URL if VITE_API_BASE is set.
const API_BASE = import.meta.env.VITE_API_BASE || "/api";

class ApiService {
  private client: AxiosInstance;

  constructor() {
    this.client = axios.create({
      baseURL: API_BASE,
      timeout: 30000,
      headers: { "Content-Type": "application/json" },
    });

    this.client.interceptors.response.use(
      (res) => res,
      (err: AxiosError) => {
        const method = err.config?.method?.toUpperCase() || 'GET';
        const url = err.config?.url || 'unknown';
        console.error(`[API ${method} ${url}]`, err.message);
        return Promise.reject(err);
      }
    );
  }

  // ---- Health / model ----
  /** Check backend service and model artifact health */
  async health(): Promise<HealthResponse> {
    const { data } = await this.client.get<HealthResponse>("/health");
    return data;
  }

  /** Retrieve active model configuration, version, and frozen parameters */
  async modelInfo(): Promise<ModelInfo> {
    const { data } = await this.client.get<ModelInfo>("/model/info");
    return data;
  }

  /**
   * Request fresh inference decision on latest completed D1 bar.
   * @param equity Portfolio equity for dynamic lot sizing (default: 10000)
   */
  async signalLatest(equity = 10000): Promise<SignalResponse> {
    const { data } = await this.client.get<SignalResponse>("/signal/latest", {
      params: { equity },
    });
    return data;
  }

  /** Retrieve risk engine status and frozen volatility thresholds */
  async riskStatus(): Promise<RiskStatus> {
    const { data } = await this.client.get<RiskStatus>("/risk/status");
    return data;
  }

  /** Retrieve consolidated walk-forward metrics across Experiment A and B */
  async researchMetrics(): Promise<ModelMetric[]> {
    const { data } = await this.client.get<ModelMetric[]>("/research/metrics");
    return data;
  }

  // ---- Data endpoints ----
  /**
   * Retrieve historical D1 OHLC price data for charting.
   * @param limit Number of candles to return (default: 500)
   */
  async ohlc(limit = 500): Promise<OHLCPoint[]> {
    const { data } = await this.client.get<OHLCPoint[]>("/data/ohlc", {
      params: { limit },
    });
    return data;
  }

  /**
   * Retrieve technical indicator telemetry aligned to D1 candles.
   * @param limit Number of records to return (default: 500)
   */
  async indicators(limit = 500): Promise<any[]> {
    const { data } = await this.client.get<any[]>("/data/indicators", {
      params: { limit },
    });
    return data;
  }

  /**
   * Retrieve external macroeconomic series (DXY, VIX, US10Y, SPX, Silver).
   * @param limit Number of records to return (default: 500)
   */
  async external(limit = 500): Promise<any[]> {
    const { data } = await this.client.get<any[]>("/data/external", {
      params: { limit },
    });
    return data;
  }

  /**
   * Retrieve out-of-sample prediction log from walk-forward evaluation.
   * @param experiment 'A' (technical) or 'B' (technical + macro)
   * @param model 'rf', 'logreg', or 'xgb'
   */
  async predictions(experiment = "A", model = "rf"): Promise<PredictionRow[]> {
    const { data } = await this.client.get<PredictionRow[]>("/data/predictions", {
      params: { experiment, model },
    });
    return data;
  }

  /**
   * Retrieve simulated backtest trades.
   * @param strategy 'risk_aware' or 'prediction_only'
   */
  async trades(strategy = "risk_aware"): Promise<TradeRow[]> {
    const { data } = await this.client.get<TradeRow[]>("/data/trades", {
      params: { strategy },
    });
    return data;
  }

  /**
   * Retrieve daily cumulative equity curve.
   * @param strategy 'risk_aware' or 'prediction_only'
   */
  async equity(strategy = "risk_aware"): Promise<EquityPoint[]> {
    const { data } = await this.client.get<EquityPoint[]>("/data/equity", {
      params: { strategy },
    });
    return data;
  }

  /**
   * Retrieve daily balance, equity, and open exposure records.
   * @param strategy 'risk_aware' or 'prediction_only'
   */
  async daily(strategy = "risk_aware"): Promise<DailyAccount[]> {
    const { data } = await this.client.get<DailyAccount[]>("/data/daily", {
      params: { strategy },
    });
    return data;
  }

  /** Retrieve summary comparative backtest statistics */
  async backtestSummary(): Promise<BacktestSummary> {
    const { data } = await this.client.get<BacktestSummary>("/data/backtest-summary");
    return data;
  }

  /** Retrieve fold split dates and sample statistics for walk-forward CV */
  async foldDetails(experiment = "A"): Promise<FoldDetail[]> {
    const { data } = await this.client.get<FoldDetail[]>("/data/fold-details", {
      params: { experiment },
    });
    return data;
  }

  /** Retrieve Gini/permutation feature importance rankings */
  async featureImportance(experiment = "A"): Promise<FeatureImportanceRow[]> {
    const { data } = await this.client.get<FeatureImportanceRow[]>("/data/feature-importance", {
      params: { experiment },
    });
    return data;
  }

  /** Retrieve SHAP interpretability reports and generated plot paths */
  async shap(): Promise<ShapInfo> {
    const { data } = await this.client.get<ShapInfo>("/data/shap");
    return data;
  }

  /** Retrieve performance benchmarks from the 2026 untouched holdout */
  async freshHoldout(): Promise<FreshHoldoutRow[]> {
    const { data } = await this.client.get<FreshHoldoutRow[]>("/data/fresh-holdout");
    return data;
  }

  /** Retrieve ablation study metrics for indicators and risk gating */
  async ablation(): Promise<AblationResult> {
    const { data } = await this.client.get<AblationResult>("/data/ablation");
    return data;
  }

  /** Retrieve volatility regime distribution analysis */
  async riskState(): Promise<RiskStateRow[]> {
    const { data } = await this.client.get<RiskStateRow[]>("/data/risk-state");
    return data;
  }

  /** Retrieve transaction cost sensitivity analysis */
  async costSensitivity(): Promise<CostSensitivityRow[]> {
    const { data } = await this.client.get<CostSensitivityRow[]>("/data/cost-sensitivity");
    return data;
  }

  /**
   * Generate full asset URL for SHAP images served by the backend static mount.
   * @param relativePath Path returned by the /data/shap API endpoint
   */
  shapImageUrl(relativePath: string): string {
    if (API_BASE === '/api') {
      return `/api${relativePath}`;
    }
    return `${API_BASE}${relativePath}`;
  }
}

export const api = new ApiService();
