"""
MetaTrader 5 <-> Python bridge — AI Gold Trading FYP (proposal Section 11.2).

Communication mechanism: versioned signal payload written atomically to the
MT5 common Files directory (file-based bridge). This avoids MT5 WebRequest
configuration issues and Strategy Tester limitations. The MQL5 Expert Advisor
reads, validates and acts on the payload; execution results are written back.

Payload is never partially visible to the EA: written to a temp file then
atomically renamed, so the EA never executes an incomplete payload.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = "1.0"
SIGNAL_FILENAME = "dexter_signal.txt"
RESULT_FILENAME = "dexter_result.txt"
LINE_SEP = "\n"


@dataclass
class SignalPayload:
    schema_version: str = SCHEMA_VERSION
    signal_id: str = ""
    timestamp_utc: str = ""
    symbol: str = "XAUUSD"
    timeframe: str = "D1"
    decision: str = "HOLD"          # BUY / SELL / HOLD
    p_up: float = 0.5
    p_down: float = 0.5
    recommended_volume: float = 0.0  # lots
    entry_session: str = ""
    exit_session: str = ""
    expiration: str = ""
    research_status: str = "research"
    validation_status: str = "pending"  # pending / validated / rejected
    execution_authorized: bool = False


@dataclass
class ExecutionResult:
    schema_version: str = SCHEMA_VERSION
    signal_id: str = ""
    timestamp_utc: str = ""
    symbol: str = "XAUUSD"
    decision: str = "HOLD"
    executed: bool = False
    order_ticket: Optional[int] = None
    fill_price: Optional[float] = None
    fill_volume: Optional[float] = None
    error_code: Optional[int] = None
    error_message: str = ""
    demo_account: bool = False


def _payload_lines(signal: SignalPayload) -> str:
    d = asdict(signal)
    lines = [f"{k}={v}" for k, v in d.items() if v is not None]
    return LINE_SEP.join(lines) + LINE_SEP


def _parse_lines(text: str) -> dict:
    out = {}
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw or "=" not in raw:
            continue
        k, v = raw.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _candidate_common_dirs() -> list[Path]:
    """Possible MT5 Common/Files directories (per-terminal instance)."""
    appdata = os.environ.get("APPDATA", "")
    base = Path(appdata) / "MetaQuotes" / "Terminal" if appdata else Path()
    out = []
    if base.exists():
        for instance in base.iterdir():
            if not instance.is_dir():
                continue
            cf = instance / "Common" / "Files"
            out.append(cf)
    # sort by the terminal instance's mtime (most recent first), skip missing
    out = [cf for cf in out if cf.exists()]
    out.sort(key=lambda cf: cf.parent.parent.stat().st_mtime, reverse=True)
    return out


def find_common_files_dir(override: Optional[str] = None) -> Path:
    """Locate the MT5 Common/Files dir. Env MT5_COMMON_FILES overrides."""
    if override:
        p = Path(override)
        if p.is_dir():
            return p
        raise FileNotFoundError(f"MT5_COMMON_FILES dir not found: {override}")
    for d in _candidate_common_dirs():
        if d.is_dir():
            return d
    raise FileNotFoundError(
        "Could not locate MT5 Common/Files directory. Set MT5_COMMON_FILES env var "
        "or run MT5 once so the terminal creates its data folder.")


def common_dir() -> Path:
    return find_common_files_dir(os.environ.get("MT5_COMMON_FILES"))


def write_signal(signal: SignalPayload, common_dir_override: Optional[str] = None) -> Path:
    """Atomically write a line-based signal payload. Returns the payload path."""
    directory = find_common_files_dir(common_dir_override or os.environ.get("MT5_COMMON_FILES"))
    directory.mkdir(parents=True, exist_ok=True)
    if not signal.signal_id:
        signal.signal_id = str(uuid.uuid4())
    signal.timestamp_utc = datetime.now(timezone.utc).isoformat()
    content = _payload_lines(signal)
    target = directory / SIGNAL_FILENAME
    tmp = directory / (SIGNAL_FILENAME + ".tmp")
    with open(tmp, "w") as f:
        f.write(content)
    os.replace(tmp, target)  # atomic on same volume
    return target


def read_signal(common_dir_override: Optional[str] = None) -> Optional[dict]:
    directory = find_common_files_dir(common_dir_override or os.environ.get("MT5_COMMON_FILES"))
    target = directory / SIGNAL_FILENAME
    if not target.exists():
        return None
    with open(target) as f:
        return _parse_lines(f.read())


def write_result(result: ExecutionResult, common_dir_override: Optional[str] = None) -> Path:
    directory = find_common_files_dir(common_dir_override or os.environ.get("MT5_COMMON_FILES"))
    directory.mkdir(parents=True, exist_ok=True)
    result.timestamp_utc = datetime.now(timezone.utc).isoformat()
    d = asdict(result)
    # booleans / None handling for line format
    lines = []
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, bool):
            lines.append(f"{k}={int(v)}")
        else:
            lines.append(f"{k}={v}")
    content = LINE_SEP.join(lines) + LINE_SEP
    target = directory / RESULT_FILENAME
    tmp = directory / (RESULT_FILENAME + ".tmp")
    with open(tmp, "w") as f:
        f.write(content)
    os.replace(tmp, target)
    return target


def read_result(common_dir_override: Optional[str] = None) -> Optional[dict]:
    directory = find_common_files_dir(common_dir_override or os.environ.get("MT5_COMMON_FILES"))
    target = directory / RESULT_FILENAME
    if not target.exists():
        return None
    with open(target) as f:
        return _parse_lines(f.read())


def clear_signal(common_dir_override: Optional[str] = None) -> None:
    directory = find_common_files_dir(common_dir_override or os.environ.get("MT5_COMMON_FILES"))
    for name in (SIGNAL_FILENAME, RESULT_FILENAME, SIGNAL_FILENAME + ".tmp",
                 RESULT_FILENAME + ".tmp"):
        p = directory / name
        if p.exists():
            p.unlink()


def is_demo_account() -> bool:
    """Best-effort demo check via MetaTrader5 package if importable/connected."""
    try:
        import MetaTrader5 as mt5  # type: ignore
        if not mt5.initialize():
            return False
        info = mt5.account_info()
        mt5.shutdown()
        if info is None:
            return False
        # ACCOUNT_TRADE_MODE_DEMO == 2
        return int(getattr(info, "trade_mode", 0)) == 2
    except Exception:
        return False
