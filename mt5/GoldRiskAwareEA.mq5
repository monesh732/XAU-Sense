//+------------------------------------------------------------------+
//|                                                   GoldRiskAwareEA.mq5 |
//| AI-Based Gold Trading Decision-Support System — MT5 Expert Advisor |
//| DEMO-ONLY. Dry-run by default. No real-account trading.            |
//+------------------------------------------------------------------+
#property copyright "FYP"
#property link      ""
#property version   "1.00"
#property strict

#include <Trade\Trade.mqh>

//--- Inputs
input int      InpMagic            = 114025;   // Project magic number
input bool     InpDryRun           = true;     // Dry-run: log only, no orders
input bool     InpKillSwitch       = false;    // Kill switch: blocks all new orders
input string   InpSignalFile       = "dexter_signal.txt";
input string   InpResultFile       = "dexter_result.txt";
input int      InpMaxBarsSignalAge = 1440;     // Max signal age in minutes (freshness)
input double   InpMaxRiskPerTrade  = 0.01;     // Max risk per trade (fraction of equity)
input double   InpMaxAggregateExp  = 0.20;     // Max aggregate exposure (fraction of equity)

//--- Globals
CTrade         g_exchange;
ulong          g_lastSignalId = 0;             // duplicate rejection
datetime       g_lastSignalTime = 0;
string         g_lastSignalIdStr = "";

//+------------------------------------------------------------------+
//| Expert initialization                                            |
//+------------------------------------------------------------------+
int OnInit()
  {
   g_exchange.SetExpertMagicNumber(InpMagic);
   g_exchange.SetDeviationInPoints(10);
   g_exchange.SetTypeFilling(ORDER_FILLING_FOK);
   // Demo-only enforcement
   if(AccountInfoInteger(ACCOUNT_TRADE_MODE) != ACCOUNT_TRADE_MODE_DEMO)
     {
      Print("ERROR: Account is not a demo account. EA disabled.");
      return(INIT_FAILED);
     }
   // Symbol must be a gold contract offered by the broker
   if(!SymbolSelect(_Symbol, true))
     {
      Print("ERROR: Cannot select symbol ", _Symbol);
      return(INIT_FAILED);
     }
   Print("GoldRiskAwareEA initialized. Symbol=", _Symbol, ", Magic=", InpMagic,
         ", DryRun=", InpDryRun, ", Demo=", (AccountInfoInteger(ACCOUNT_TRADE_MODE)==ACCOUNT_TRADE_MODE_DEMO));
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
//| Expert deinitialization                                          |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   Print("GoldRiskAwareEA deinitialized, reason=", reason);
  }

//+------------------------------------------------------------------+
//| Expert tick function                                             |
//+------------------------------------------------------------------+
void OnTick()
  {
   if(InpKillSwitch) return;

   // Read the Python-generated signal
   string signalPath = TerminalInfoString(TERMINAL_COMMONDATA_PATH) + "\\" + InpSignalFile;
   int handle = FileOpen(signalPath, FILE_READ|FILE_COMMON|FILE_TXT, ',');
   if(handle <= 0) return;  // no signal yet

   // Parse line-based key=value payload
   string decision = "";
   double pUp = 0.5, pDown = 0.5, volume = 0.0;
   string signalIdStr = "", symbol = "", timeframe = "", timestamp = "";
   string entrySession = "", exitSession = "";
   bool   executionAuthorized = false;
   while(!FileIsEnding(handle))
     {
      string line = FileReadString(handle);
      if(StringLen(line) == 0) continue;
      int pos = StringFind(line, "=", 0);
      if(pos < 0) continue;
      string key = StringSubstring(line, 0, pos);
      string val = StringSubstring(line, pos + 1);
      if(key == "decision")           decision = val;
      else if(key == "p_up")          pUp = StrToDouble(val);
      else if(key == "p_down")        pDown = StrToDouble(val);
      else if(key == "signal_id")     signalIdStr = val;
      else if(key == "symbol")        symbol = val;
      else if(key == "timeframe")     timeframe = val;
      else if(key == "timestamp_utc") timestamp = val;
      else if(key == "recommended_volume") volume = StrToDouble(val);
      else if(key == "entry_session") entrySession = val;
      else if(key == "exit_session")  exitSession = val;
      else if(key == "execution_authorized") executionAuthorized = (val == "1");
     }
   FileClose(handle);

   // Validate schema / symbol / timeframe
   if(symbol != _Symbol || timeframe != "D1") return;
   if(decision != "BUY" && decision != "SELL" && decision != "HOLD") return;

   // Duplicate rejection
   if(signalIdStr == g_lastSignalIdStr) return;
   
   // Freshness: reject stale signals
   datetime sigTime = StrToTime(timestamp);
   if(sigTime == 0 || (TimeCurrent() - sigTime) > InpMaxBarsSignalAge * 60)
     {
      Print("Stale signal rejected, age minutes=", (TimeCurrent()-sigTime)/60);
      return;
     }

   // Demo + execution authorization check
   if(AccountInfoInteger(ACCOUNT_TRADE_MODE) != ACCOUNT_TRADE_MODE_DEMO)
     {
      Print("Reject: not a demo account.");
      return;
     }
   if(!executionAuthorized)
     {
      Print("Execution not authorized by research config (dry-run).");
      // still record the decision in result file for transparency
      WriteResult(signalIdStr, decision, false, 0, 0, 0, 0, "not_authorized");
      g_lastSignalIdStr = signalIdStr;
      return;
   }

   // Risk-state gating: HIGH risk -> no new exposure (HOLD)
   // The Python decision engine already enforces this; the EA respects HOLD.
   if(decision == "HOLD")
     {
      WriteResult(signalIdStr, decision, false, 0, 0, 0, 0, "hold");
      g_lastSignalIdStr = signalIdStr;
      return;
     }

   // Lot validation against broker contract specs
   double volMin = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double volMax = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double volStep = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(volume < volMin || volume > volMax || volume <= 0)
     {
      Print("Reject: volume ", volume, " outside [", volMin, ",", volMax, "]");
      WriteResult(signalIdStr, decision, false, 0, 0, 0, 0, "invalid_volume");
      g_lastSignalIdStr = signalIdStr;
      return;
   }
   // Round down to lot step
   volume = MathFloor(volume / volStep) * volStep;
   if(volume < volMin)
     {
      Print("Reject: volume below min after lot-step rounding.");
      WriteResult(signalIdStr, decision, false, 0, 0, 0, 0, "below_min_lot");
      g_lastSignalIdStr = signalIdStr;
      return;
   }

   // Margin check
   double marginFree = AccountInfoDouble(ACCOUNT_MARGIN_FREE);
   double tickValue = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   double approxMargin = volume * SymbolInfoDouble(_Symbol, SYMBOL_ASK) * 0.05; // 5% margin assumption
   if(approxMargin > marginFree)
     {
      Print("Reject: insufficient free margin.");
      WriteResult(signalIdStr, decision, false, 0, 0, 0, 0, "insufficient_margin");
      g_lastSignalIdStr = signalIdStr;
      return;
   }

   // Aggregate exposure cap: count existing positions with this magic
   double aggregateNotional = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(PositionSelectByTicket(ticket))
        {
         if(PositionGetInteger(POSITION_MAGIC) == InpMagic)
           aggregateNotional += PositionGetDouble(POSITION_VOLUME) * PositionGetDouble(POSITION_PRICE_OPEN);
        }
     }
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   if(aggregateNotional + volume * SymbolInfoDouble(_Symbol, SYMBOL_ASK) > InpMaxAggregateExp * equity)
     {
      Print("Reject: aggregate exposure cap reached.");
      WriteResult(signalIdStr, decision, false, 0, 0, 0, 0, "aggregate_cap");
      g_lastSignalIdStr = signalIdStr;
      return;
   }

   // Place order (unless dry-run)
   if(InpDryRun)
     {
      Print("DRY-RUN: would ", decision, " ", volume, " lots ", _Symbol);
      WriteResult(signalIdStr, decision, false, 0, 0, 0, 0, "dry_run");
     }
   else
     {
      ENUM_ORDER_TYPE type = (decision == "BUY") ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
      double price = (type == ORDER_TYPE_BUY) ? SymbolInfoDouble(_Symbol, SYMBOL_ASK) :
                                               SymbolInfoDouble(_Symbol, SYMBOL_BID);
      if(g_exchange.Buy(volume, _Symbol, price, 0, 0, "GoldRiskAwareEA") ||
         g_exchange.Sell(volume, _Symbol, price, 0, 0, "GoldRiskAwareEA"))
        {
         ulong ticket = g_exchange.ResultOrderTicket();
         Print("Order placed: ", decision, " ", volume, " lots, ticket=", ticket);
         WriteResult(signalIdStr, decision, true, ticket, price, volume, 0, "ok");
        }
      else
        {
         Print("OrderSend error: ", GetLastError());
         WriteResult(signalIdStr, decision, false, 0, 0, 0, GetLastError(), ErrorDescription(GetLastError()));
        }
     }

   g_lastSignalIdStr = signalIdStr;
   g_lastSignalTime = TimeCurrent();

   // Scheduled exits: close positions whose exit session has arrived
   CheckScheduledExits(exitSession);
  }

//+------------------------------------------------------------------+
//| Write execution result back to Common/Files                      |
//+------------------------------------------------------------------+
void WriteResult(string signalId, string decision, bool executed, ulong ticket,
                 double fillPrice, double fillVolume, int errorCode, string errorMsg)
  {
   string path = TerminalInfoString(TERMINAL_COMMONDATA_PATH) + "\\" + InpResultFile;
   int h = FileOpen(path, FILE_WRITE|FILE_COMMON|FILE_TXT, ',');
   if(h <= 0) return;
   FileWriteString(h, "schema_version=1.0");
   FileWriteString(h, "\n");
   FileWriteString(h, "signal_id=" + signalId);
   FileWriteString(h, "\n");
   FileWriteString(h, "timestamp_utc=" + TimeToString(TimeCurrent(), TIME_DATE|TIME_MINUTES));
   FileWriteString(h, "\n");
   FileWriteString(h, "symbol=" + _Symbol);
   FileWriteString(h, "\n");
   FileWriteString(h, "decision=" + decision);
   FileWriteString(h, "\n");
   FileWriteString(h, "executed=" + ((executed) ? "1" : "0"));
   FileWriteString(h, "\n");
   FileWriteString(h, "order_ticket=" + IntegerToString(ticket));
   FileWriteString(h, "\n");
   FileWriteString(h, "fill_price=" + DoubleToString(fillPrice, 2));
   FileWriteString(h, "\n");
   FileWriteString(h, "fill_volume=" + DoubleToString(fillVolume, 2));
   FileWriteString(h, "\n");
   FileWriteString(h, "error_code=" + IntegerToString(errorCode));
   FileWriteString(h, "\n");
   FileWriteString(h, "error_message=" + errorMsg);
   FileWriteString(h, "\n");
   FileWriteString(h, "demo_account=1");
   FileClose(h);
  }

//+------------------------------------------------------------------+
//| Close positions at their scheduled exit session                  |
//+------------------------------------------------------------------+
void CheckScheduledExits(string exitSession)
  {
   // exitSession is a date string "YYYY-MM-DD"; if today >= exit date, close magic positions
   if(StringLen(exitSession) == 0) return;
   datetime exitTime = StrToTime(exitSession + " 00:00");
   if(exitTime == 0) return;
   if(TimeCurrent() >= exitTime)
     {
      for(int i = PositionsTotal() - 1; i >= 0; i--)
        {
         ulong ticket = PositionGetTicket(i);
         if(PositionSelectByTicket(ticket) && PositionGetInteger(POSITION_MAGIC) == InpMagic)
           {
            if(InpDryRun) Print("DRY-RUN: would close position ", ticket);
            else g_exchange.PositionClose(ticket);
           }
        }
     }
  }

//+------------------------------------------------------------------+
//|                                                                  |
//+------------------------------------------------------------------+
