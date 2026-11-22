import { createContext, useContext, useState, useEffect, useCallback, useRef } from "react";
import { useLocation, useNavigate, Link } from "react-router-dom";
import {
  LayoutDashboard, TrendingUp, Brain, ShieldAlert,
  BarChart3, LineChart, Sparkles, BookOpen,
  Menu, ChevronLeft, ChevronRight,
} from "lucide-react";
import { api } from "@/api";

/* ================================================================
   API Health Context
   ================================================================ */
type ApiState = "connecting" | "connected" | "disconnected" | "retrying";

interface ApiHealthContextType {
  status: ApiState;
  lastChecked: Date | null;
  retry: () => void;
}

const ApiHealthContext = createContext<ApiHealthContextType>({
  status: "connecting",
  lastChecked: null,
  retry: () => {},
});

export function useApiHealth() {
  return useContext(ApiHealthContext);
}

function ApiHealthProvider({ children }: { children: React.ReactNode }) {
  const [status, setStatus] = useState<ApiState>("connecting");
  const [lastChecked, setLastChecked] = useState<Date | null>(null);
  const retryCount = useRef(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const mountedRef = useRef(true);

  const checkHealth = useCallback(async () => {
    if (!mountedRef.current) return;
    try {
      await api.health();
      if (mountedRef.current) {
        setStatus("connected");
        setLastChecked(new Date());
        retryCount.current = 0;
      }
    } catch {
      if (mountedRef.current) {
        retryCount.current += 1;
        if (retryCount.current <= 3) {
          setStatus("retrying");
          const delay = Math.min(2000 * Math.pow(2, retryCount.current - 1), 15000);
          timerRef.current = setTimeout(checkHealth, delay);
        } else {
          setStatus("disconnected");
        }
      }
    }
  }, []);

  const retry = useCallback(() => {
    retryCount.current = 0;
    setStatus("connecting");
    checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    mountedRef.current = true;
    checkHealth();
    const interval = setInterval(() => {
      if (mountedRef.current && retryCount.current === 0) {
        checkHealth();
      }
    }, 60000);
    return () => {
      mountedRef.current = false;
      clearInterval(interval);
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, [checkHealth]);

  return (
    <ApiHealthContext.Provider value={{ status, lastChecked, retry }}>
      {children}
    </ApiHealthContext.Provider>
  );
}

/* ================================================================
   Navigation Configuration
   ================================================================ */
const NAV_GROUPS = [
  {
    label: "WORKSPACE",
    items: [
      { path: "/", label: "Overview", icon: LayoutDashboard },
      { path: "/market", label: "Market Analysis", icon: TrendingUp },
      { path: "/predictions", label: "AI Predictions", icon: Brain },
      { path: "/risk", label: "Risk Management", icon: ShieldAlert },
    ],
  },
  {
    label: "RESEARCH",
    items: [
      { path: "/models", label: "Model Comparison", icon: BarChart3 },
      { path: "/backtest", label: "Backtesting", icon: LineChart },
      { path: "/xai", label: "Explainable AI", icon: Sparkles },
    ],
  },
  {
    label: "SYSTEM",
    items: [
      { path: "/research", label: "Research & System", icon: BookOpen },
    ],
  },
] as const;

/* ================================================================
   Connection Indicator
   ================================================================ */
function ConnectionIndicator({ compact = false }: { compact?: boolean }) {
  const { status, retry } = useApiHealth();

  const config: Record<ApiState, { color: string; bg: string; label: string }> = {
    connecting: { color: "text-yellow-400", bg: "bg-yellow-400", label: "Connecting..." },
    connected: { color: "text-emerald-400", bg: "bg-emerald-400", label: "Connected" },
    disconnected: { color: "text-red-400", bg: "bg-red-400", label: "Disconnected" },
    retrying: { color: "text-yellow-400", bg: "bg-yellow-400", label: "Retrying..." },
  };

  const c = config[status];

  return (
    <button
      onClick={status === "disconnected" ? retry : undefined}
      className={`flex items-center gap-1.5 ${compact ? 'px-2 py-1' : 'px-2.5 py-1.5'} rounded-md transition-colors ${status === 'disconnected' ? 'hover:bg-red-500/10 cursor-pointer' : 'cursor-default'}`}
      title={status === "disconnected" ? "Click to retry" : `API: ${c.label}`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${c.bg} ${status === 'connecting' || status === 'retrying' ? 'animate-pulse' : ''}`} />
      <span className={`text-xs font-medium ${c.color}`}>{c.label}</span>
    </button>
  );
}

/* ================================================================
   Sidebar
   ================================================================ */
function Sidebar({
  collapsed,
  onToggle,
  mobileOpen,
  onMobileClose,
}: {
  collapsed: boolean;
  onToggle: () => void;
  mobileOpen: boolean;
  onMobileClose: () => void;
}) {
  const location = useLocation();
  const navigate = useNavigate();

  const handleNavClick = (path: string) => {
    navigate(path);
    onMobileClose();
  };

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 bg-black/60 z-40 lg:hidden backdrop-blur-sm"
          onClick={onMobileClose}
          onKeyDown={(e) => e.key === 'Escape' && onMobileClose()}
        />
      )}

      <aside
        className={`
          fixed top-0 bottom-0 left-0 z-50
          flex flex-col
          bg-sidebar border-r border-subtle
          transition-all duration-200 ease-out
          ${collapsed ? 'w-[72px]' : 'w-[248px]'}
          ${mobileOpen ? 'translate-x-0' : '-translate-x-full'}
          lg:translate-x-0
        `}
      >
        <div className={`flex items-center h-14 border-b border-subtle shrink-0 ${collapsed ? 'justify-center px-2' : 'px-5'}`}>
          {!collapsed && (
            <Link to="/" className="flex items-center gap-2.5 group" onClick={onMobileClose}>
              <div className="w-7 h-7 rounded-lg bg-gold-500 flex items-center justify-center">
                <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
                  <path d="M7 1L13 7L7 13L1 7L7 1Z" fill="#0B1018" strokeWidth="0"/>
                  <path d="M7 4L10 7L7 10L4 7L7 4Z" fill="#0B1018" opacity="0.3"/>
                </svg>
              </div>
              <span className="text-lg font-bold tracking-tight text-gold">
                DEXTER
              </span>
            </Link>
          )}
          {collapsed && (
            <div className="w-8 h-8 rounded-lg bg-gold-500 flex items-center justify-center">
              <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
                <path d="M7 1L13 7L7 13L1 7L7 1Z" fill="#0B1018"/>
              </svg>
            </div>
          )}
        </div>

        <nav className="flex-1 overflow-y-auto scrollbar-hide py-3 px-3">
          {NAV_GROUPS.map((group) => (
            <div key={group.label} className="mb-4">
              {!collapsed && (
                <div className="px-3 mb-1.5">
                  <span className="text-[10px] font-semibold tracking-[0.1em] text-surface-500 uppercase">
                    {group.label}
                  </span>
                </div>
              )}
              <div className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const isActive = location.pathname === item.path;
                  return (
                    <button
                      key={item.path}
                      onClick={() => handleNavClick(item.path)}
                      className={`
                        w-full flex items-center gap-3 rounded-lg text-sm font-medium
                        transition-all duration-150 group relative
                        ${collapsed ? 'justify-center px-2 py-2.5' : 'px-3 py-2'}
                        ${isActive
                          ? 'bg-gold-500/10 text-gold-400'
                          : 'text-surface-500 hover:text-slate-200 hover:bg-white/[0.03]'
                        }
                      `}
                      title={collapsed ? item.label : undefined}
                    >
                      {isActive && (
                        <span className="absolute left-0 top-1/2 -translate-y-1/2 w-[3px] h-5 rounded-r-full bg-gold-500" />
                      )}
                      <Icon size={18} className={isActive ? 'text-gold-400' : 'text-surface-500 group-hover:text-slate-300'} />
                      {!collapsed && <span>{item.label}</span>}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className={`border-t border-subtle p-3 shrink-0 ${collapsed ? 'flex flex-col items-center gap-2' : ''}`}>
          {!collapsed && (
            <div className="flex items-center gap-2 px-2 mb-2">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
              <span className="text-[11px] text-surface-500">Research Build · v1.0</span>
            </div>
          )}
          <button
            onClick={onToggle}
            className="hidden lg:flex items-center justify-center w-full rounded-lg py-1.5 text-surface-500 hover:text-slate-300 hover:bg-white/[0.03] transition-colors"
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
          </button>
        </div>
      </aside>
    </>
  );
}

/* ================================================================
   Top Header Bar
   ================================================================ */
function Header({
  onMobileMenuToggle,
}: {
  onMobileMenuToggle: () => void;
}) {
  const location = useLocation();

  const pageTitles: Record<string, string> = {
    "/": "Overview",
    "/market": "Market Analysis",
    "/predictions": "AI Predictions",
    "/risk": "Risk Management",
    "/models": "Model Comparison",
    "/backtest": "Backtesting",
    "/xai": "Explainable AI",
    "/research": "Research & System",
  };

  const currentTitle = pageTitles[location.pathname] || "DEXTER";

  return (
    <header
      className="sticky top-0 z-30 h-14 border-b border-subtle bg-app/80 backdrop-blur-xl flex items-center justify-between px-4 lg:px-6"
    >
      <div className="flex items-center gap-3">
        <button
          className="lg:hidden p-2 -ml-2 rounded-lg text-surface-500 hover:text-slate-200 hover:bg-white/[0.03] transition-colors"
          onClick={onMobileMenuToggle}
        >
          <Menu size={20} />
        </button>
        <h1 className="text-sm font-semibold text-slate-200">{currentTitle}</h1>
      </div>

      <div className="flex items-center gap-2">
        <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-elevated border border-subtle">
          <span className="text-xs font-medium text-gold-400">XAUUSD</span>
          <span className="text-[10px] text-surface-500">·</span>
          <span className="text-xs text-surface-500">D1</span>
        </div>
        <ConnectionIndicator />
      </div>
    </header>
  );
}

/* ================================================================
   Layout Shell
   ================================================================ */
export function Layout({ children }: { children: React.ReactNode }) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && mobileOpen) setMobileOpen(false);
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [mobileOpen]);

  useEffect(() => {
    if (mobileOpen) {
      document.body.style.overflow = 'hidden';
    } else {
      document.body.style.overflow = '';
    }
    return () => { document.body.style.overflow = ''; };
  }, [mobileOpen]);

  return (
    <ApiHealthProvider>
      <div className="min-h-screen bg-app text-foreground">
        <Sidebar
          collapsed={collapsed}
          onToggle={() => setCollapsed(!collapsed)}
          mobileOpen={mobileOpen}
          onMobileClose={() => setMobileOpen(false)}
        />

        <div
          className="lg:transition-[margin-left] lg:duration-200 lg:ease-out min-h-screen flex flex-col"
          style={{
            marginLeft: `var(--sidebar-offset, 0px)`,
          }}
        >
          <style>{`
            @media (min-width: 1024px) {
              :root { --sidebar-offset: ${collapsed ? '72px' : '248px'}; }
            }
            @media (max-width: 1023px) {
              :root { --sidebar-offset: 0px; }
            }
          `}</style>

          <Header
            onMobileMenuToggle={() => setMobileOpen(!mobileOpen)}
          />

          <main className="flex-1 p-4 lg:p-6 xl:p-8 min-w-0">
            {children}
          </main>
        </div>
      </div>
    </ApiHealthProvider>
  );
}
