import { useEffect, useRef, useState, useCallback } from "react";
import { createChart, ColorType, CandlestickSeries, LineSeries, AreaSeries } from "lightweight-charts";
import type { IChartApi, ISeriesApi } from "lightweight-charts";

/* ================================================================
   Theme Constants
   ================================================================ */
const CHART_COLORS = {
  background: '#0B1018',
  text: '#64748B',
  grid: '#1E2A3A',
  crosshair: '#475569',
  upColor: '#22C55E',
  downColor: '#EF4444',
  lineColor: '#D6B56A',
  areaTop: 'rgba(214, 181, 106, 0.3)',
  areaBottom: 'rgba(214, 181, 106, 0.02)',
};

/* ================================================================
   Validation helpers
   ================================================================ */
function isValidNumber(v: any): boolean {
  return typeof v === "number" && !isNaN(v) && isFinite(v);
}

function isValidTime(v: any): boolean {
  if (typeof v === "string" && v.length >= 10) return true; // YYYY-MM-DD
  if (typeof v === "number" && v > 0) return true; // Unix timestamp
  return false;
}

/* ================================================================
   Data sanitization
   ================================================================ */
/**
 * Sanitize and sort candlestick records for TradingView Lightweight Charts.
 * Removes duplicate timestamps, NaNs, and bars where high < low.
 * @param raw Array of raw candlestick objects
 * @returns Sorted array of validated OHLC points
 */
export function sanitizeCandlestickData(raw: any[]): Array<{ time: string; open: number; high: number; low: number; close: number }> {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();

  const result = raw
    .filter((d: any) => {
      if (!d) return false;
      const timeVal = d.time || d.date;
      if (!isValidTime(timeVal)) return false;
      if (!isValidNumber(d.open) || !isValidNumber(d.high) || !isValidNumber(d.low) || !isValidNumber(d.close)) return false;
      if (d.high < d.low) return false;
      const timeKey = String(timeVal);
      if (seen.has(timeKey)) return false;
      seen.add(timeKey);
      return true;
    })
    .map((d: any) => ({
      time: String(d.time || d.date),
      open: d.open,
      high: d.high,
      low: d.low,
      close: d.close,
    }))
    .sort((a, b) => (a.time < b.time ? -1 : a.time > b.time ? 1 : 0));

  return result;
}

/**
 * Sanitize and sort time-series points for line and area series.
 * @param raw Array of raw value objects
 * @returns Sorted array of validated time-value points
 */
export function sanitizeLineData(raw: any[]): Array<{ time: string; value: number }> {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();

  return raw
    .filter((d: any) => {
      if (!d) return false;
      const timeVal = d.time || d.date;
      if (!isValidTime(timeVal)) return false;
      if (!isValidNumber(d.value)) return false;
      const timeKey = String(timeVal);
      if (seen.has(timeKey)) return false;
      seen.add(timeKey);
      return true;
    })
    .map((d: any) => ({
      time: String(d.time || d.date),
      value: d.value,
    }))
    .sort((a, b) => (a.time < b.time ? -1 : a.time > b.time ? 1 : 0));
}

/* ================================================================
   useResizeObserver hook
   ================================================================ */
function useResizeObserver(ref: React.RefObject<HTMLDivElement | null>, callback: (entry: ResizeObserverEntry) => void) {
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        callback(entry);
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [ref, callback]);
}

/* ================================================================
   CandlestickChart
   ================================================================ */
interface CandlestickChartProps {
  data: Array<{ time?: string; date?: string; open: number; high: number; low: number; close: number }>;
  height?: number;
  className?: string;
  showVolume?: boolean;
}

/**
 * Interactive financial candlestick chart powered by TradingView Lightweight Charts v5.
 * Features auto-resizing, crosshair inspection, and custom dark institutional theme.
 */
export function CandlestickChart({ data, height, className }: CandlestickChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    if (chartRef.current) {
      try { chartRef.current.remove(); } catch { /* ignore */ }
      chartRef.current = null;
      seriesRef.current = null;
    }

    try {
      const cleanData = sanitizeCandlestickData(data);

      if (cleanData.length === 0) {
        setError(`No valid chart data (received ${data?.length || 0} raw points)`);
        return;
      }

      const chart = createChart(container, {
        layout: {
          background: { type: ColorType.Solid, color: CHART_COLORS.background },
          textColor: CHART_COLORS.text,
          fontFamily: "'Inter', system-ui, sans-serif",
          fontSize: 11,
        },
        grid: {
          vertLines: { color: CHART_COLORS.grid, style: 1 },
          horzLines: { color: CHART_COLORS.grid, style: 1 },
        },
        crosshair: {
          mode: 0,
          vertLine: { color: CHART_COLORS.crosshair, width: 1, style: 2, labelBackgroundColor: '#253041' },
          horzLine: { color: CHART_COLORS.crosshair, width: 1, style: 2, labelBackgroundColor: '#253041' },
        },
        rightPriceScale: {
          borderColor: CHART_COLORS.grid,
          scaleMargins: { top: 0.1, bottom: 0.05 },
        },
        timeScale: {
          borderColor: CHART_COLORS.grid,
          timeVisible: false,
          rightOffset: 5,
          barSpacing: 6,
          fixLeftEdge: true,
          fixRightEdge: true,
        },
        width: container.clientWidth,
        height: height || container.clientHeight || 400,
        handleScroll: { vertTouchDrag: false },
      });

      const series = chart.addSeries(CandlestickSeries, {
        upColor: CHART_COLORS.upColor,
        downColor: CHART_COLORS.downColor,
        borderUpColor: CHART_COLORS.upColor,
        borderDownColor: CHART_COLORS.downColor,
        wickUpColor: CHART_COLORS.upColor,
        wickDownColor: CHART_COLORS.downColor,
      });

      series.setData(cleanData as any);
      chart.timeScale().fitContent();

      chartRef.current = chart;
      seriesRef.current = series;
      setError(null);
    } catch (err: any) {
      console.error("CandlestickChart error:", err);
      setError(err?.message || "Chart rendering failed");
    }

    return () => {
      if (chartRef.current) {
        try { chartRef.current.remove(); } catch { /* ignore */ }
        chartRef.current = null;
        seriesRef.current = null;
      }
    };
  }, [data, height]);

  const handleResize = useCallback((entry: ResizeObserverEntry) => {
    if (chartRef.current) {
      const { width } = entry.contentRect;
      const h = height || entry.contentRect.height;
      if (width > 0 && h > 0) {
        chartRef.current.applyOptions({ width, height: h });
      }
    }
  }, [height]);

  useResizeObserver(containerRef, handleResize);

  if (error) {
    return (
      <div className={`flex flex-col items-center justify-center h-full text-surface-500 ${className || ''}`}>
        <svg className="w-8 h-8 mb-2 text-surface-500/50" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
        </svg>
        <span className="text-xs">{error}</span>
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className={className || ""}
      style={{ width: "100%", height: height ? `${height}px` : "100%", minHeight: "200px" }}
    />
  );
}

/* ================================================================
   LineChart (for equity curves, etc.)
   ================================================================ */
interface LineChartProps {
  data: Array<{ time?: string; date?: string; value: number }>;
  height?: number;
  className?: string;
  color?: string;
  areaChart?: boolean;
}

/**
 * Performance time-series line / area chart for cumulative equity curves.
 */
export function LineChart({ data, height, className, color, areaChart }: LineChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    if (chartRef.current) {
      try { chartRef.current.remove(); } catch { /* ignore */ }
      chartRef.current = null;
    }

    try {
      const cleanData = sanitizeLineData(data);
      if (cleanData.length === 0) {
        setError(`No valid data (received ${data?.length || 0} points)`);
        return;
      }

      const chart = createChart(container, {
        layout: {
          background: { type: ColorType.Solid, color: CHART_COLORS.background },
          textColor: CHART_COLORS.text,
          fontFamily: "'Inter', system-ui, sans-serif",
          fontSize: 11,
        },
        grid: {
          vertLines: { color: CHART_COLORS.grid, style: 1 },
          horzLines: { color: CHART_COLORS.grid, style: 1 },
        },
        crosshair: {
          mode: 0,
          vertLine: { color: CHART_COLORS.crosshair, width: 1, style: 2, labelBackgroundColor: '#253041' },
          horzLine: { color: CHART_COLORS.crosshair, width: 1, style: 2, labelBackgroundColor: '#253041' },
        },
        rightPriceScale: {
          borderColor: CHART_COLORS.grid,
          scaleMargins: { top: 0.1, bottom: 0.05 },
        },
        timeScale: {
          borderColor: CHART_COLORS.grid,
          timeVisible: false,
          rightOffset: 5,
          fixLeftEdge: true,
          fixRightEdge: true,
        },
        width: container.clientWidth,
        height: height || container.clientHeight || 300,
        handleScroll: { vertTouchDrag: false },
      });

      const lineColor = color || CHART_COLORS.lineColor;

      if (areaChart) {
        const series = chart.addSeries(AreaSeries, {
          lineColor,
          topColor: CHART_COLORS.areaTop,
          bottomColor: CHART_COLORS.areaBottom,
          lineWidth: 2,
        });
        series.setData(cleanData as any);
      } else {
        const series = chart.addSeries(LineSeries, {
          color: lineColor,
          lineWidth: 2,
        });
        series.setData(cleanData as any);
      }

      chart.timeScale().fitContent();
      chartRef.current = chart;
      setError(null);
    } catch (err: any) {
      console.error("LineChart error:", err);
      setError(err?.message || "Chart rendering failed");
    }

    return () => {
      if (chartRef.current) {
        try { chartRef.current.remove(); } catch { /* ignore */ }
        chartRef.current = null;
      }
    };
  }, [data, height, color, areaChart]);

  const handleResize = useCallback((entry: ResizeObserverEntry) => {
    if (chartRef.current) {
      const { width } = entry.contentRect;
      const h = height || entry.contentRect.height;
      if (width > 0 && h > 0) {
        chartRef.current.applyOptions({ width, height: h });
      }
    }
  }, [height]);

  useResizeObserver(containerRef, handleResize);

  if (error) {
    return (
      <div className={`flex flex-col items-center justify-center h-full text-surface-500 ${className || ''}`}>
        <span className="text-xs">{error}</span>
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className={className || ""}
      style={{ width: "100%", height: height ? `${height}px` : "100%", minHeight: "200px" }}
    />
  );
}
