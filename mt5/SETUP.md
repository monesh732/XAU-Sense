# MT5 Integration Setup — AI Gold Trading FYP

## Status
- MetaTrader 5 terminal: **INSTALLED** at `C:/Program Files/MetaTrader 5/terminal64.exe`
- Python `MetaTrader5` package: **INSTALLED** (v5.0.6231)
- Terminal running / authorized: **NOT VERIFIED** (`mt5.initialize()` returns "Terminal: Authorization failed")
- Live demo-order testing: **PENDING** — requires a human to log into a demo account

No real-money trading is possible by design (demo-only enforcement + dry-run default).

## Files
- `mt5/bridge.py` — Python side: atomic line-based signal/result payloads in the MT5 Common/Files folder
- `mt5/GoldRiskAwareEA.mq5` — MQL5 Expert Advisor: reads the signal, validates, executes (demo-only), logs results
- `mt5/SETUP.md` — this file

## 1. Prerequisites (manual — human action required)
1. Install MetaTrader 5 (already installed here).
2. Launch the terminal and log into a **demo** account (not real).
   - Do NOT hardcode credentials; enter them interactively in the terminal.
   - Verify `AccountInfoInteger(ACCOUNT_TRADE_MODE) == ACCOUNT_TRADE_MODE_DEMO`.
3. Confirm your broker offers a gold contract. The symbol may not be exactly `XAUUSD`
   (common variants: `XAUUSD`, `GOLD`, `XAUUSDm`). Update `InpSignalFile` handling / symbol
   checks in the EA and `config/config.yaml` `mt5.symbol` to match your broker.
4. Note contract specs from MT5 (Market Watch -> Symbols -> Properties):
   - Minimum/maximum volume, volume step, tick size, tick value, margin requirement.
   - Update `config/config.yaml` `[risk]` contract values before demo trading.

## 2. Locate the Common/Files directory (bridge location)
The bridge writes `dexter_signal.txt` / `dexter_result.txt` to the MT5 terminal's
`Common/Files` folder, e.g.:
```
C:/Users/<user>/AppData/Roaming/MetaQuotes/Terminal/<instance>/Common/Files/
```
Set `MT5_COMMON_FILES` env var to that path, or let `bridge.py` auto-detect the most
recent terminal instance under `%APPDATA%/MetaQuotes/Terminal/*/Common/Files`.

## 3. Compile the EA
1. Copy `mt5/GoldRiskAwareEA.mq5` into the terminal's `MQL5/Experts/` folder
   (e.g. `.../Terminal/<instance>/MQL5/Experts/GoldRiskAwareEA.mq5`).
2. Open MetaEditor64.exe, open the EA, press Compile.
   - Requires the standard library include `Trade\Trade.mqh` (ships with MT5).
3. Address any compile errors (broker-specific symbol/volume handling).

Attempted command-line compile:
```
"C:/Program Files/MetaTrader 5/MetaEditor64.exe" /compile "D:/FYP/mt5/GoldRiskAwareEA.mq5"
```
This may fail outside the terminal's MQL5 include path — MetaEditor GUI compile is recommended.

## 4. Attach the EA
1. In MT5, open the XAUUSD (or broker gold symbol) D1 chart.
2. Drag `GoldRiskAwareEA` onto the chart.
3. Enable "Algo Trading" (toolbar) and allow DLL/live trading as needed.
4. Inputs: set `InpDryRun=true` (default) for logging only; flip to `false` only after
   manual opt-in and verification on demo.

## 5. Signal flow
1. Run frozen inference: `python run_project.py predict` (writes a decision).
2. To bridge to MT5, call `mt5/bridge.py write_signal(...)` with the decision payload;
   this atomically writes `dexter_signal.txt` to Common/Files.
3. The EA reads it on the next tick, validates (schema, symbol, freshness, duplicates,
   demo-only, margin, lot, exposure caps), and executes or logs rejection.
4. The EA writes `dexter_result.txt` with the execution outcome.

## 6. Safeguards (all implemented)
- Dry-run mode enabled by default (`InpDryRun=true`).
- Demo-only account validation (EA aborts on real accounts).
- Manual opt-in: `execution_authorized` must be true in the signal for any order.
- Kill switch (`InpKillSwitch`).
- Max position size, max aggregate exposure, per-trade risk budget.
- Lot min/max/step validation + rounding down.
- Free-margin check before ordering.
- Stale-signal rejection (configurable age).
- Duplicate signal rejection (signal_id tracking).
- HOLD = no new order (existing positions still exit on schedule).
- No real-account trading possible.

## 7. Pending (human intervention)
- [ ] Log into a demo account in the MT5 terminal.
- [ ] Confirm broker gold symbol name and contract specs; update config + EA.
- [ ] Compile the EA in MetaEditor.
- [ ] Demonstrate BUY / SELL / HOLD on demo (dry-run first, then manual opt-in).
- [ ] Verify scheduled t+3 exits and disconnection/restart recovery.

## 8. Dry-run verification (no MT5 login needed)
`python mt5/bridge.py` write/read functions were unit-tested with a temporary directory
(signal + result round-trip, duplicate/clear behavior). `mt5-check` CLI reports the
terminal/package state.
