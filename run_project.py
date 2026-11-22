#!/usr/bin/env python
"""
AI Gold Trading FYP — project CLI (proposal Section 12).

Commands:
  verify      Run data pipeline tests (Gate 1)
  collect     Download US10Y (FRED DGS10) into ext/us10y.csv
  preprocess  Build H1->D1 + Experiment A/B features
  train       Walk-forward training for Experiments A & B
  backtest    Run prediction-only vs risk-aware backtest
  evaluate    Fresh holdout evaluation on untouched 2026 data
  predict     Frozen inference (CLI decision for latest data)
  dashboard   Launch Streamlit dashboard
  api         Launch FastAPI inference service (localhost:8000)
  web         Launch FastAPI backend + React frontend (localhost:8000 + :5173)
  mt5-check   Verify MT5 installation / environment
  test        Run the full pytest suite
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Ensure we use venv python if available
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
if VENV_PY.exists():
    PY = str(VENV_PY)
else:
    PY = sys.executable


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def run(cmd: list[str], cwd: str | None = None) -> int:
    print(f"[run] {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd or str(ROOT)).returncode


def cmd_verify() -> int:
    return run([PY, "-m", "pytest", "preprocess/test_gate1.py", "-v"])


def cmd_collect() -> int:
    code = (
        "import urllib.request; "
        "url='https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10&cosd=2019-01-01&coed=2026-09-30'; "
        "data=urllib.request.urlopen(url,timeout=30).read().decode(); "
        "open('ext/us10y_raw_download.csv','w').write(data); "
        "import pandas as pd; "
        "r=pd.read_csv('ext/us10y_raw_download.csv'); r['DGS10']=pd.to_numeric(r['DGS10'],errors='coerce'); "
        "o=pd.DataFrame({'obs_date':pd.to_datetime(r['observation_date']).dt.normalize(),'value':r['DGS10']}); "
        "o=o.dropna().drop_duplicates('obs_date').sort_values('obs_date'); o.to_csv('ext/us10y.csv',index=False); "
        "print('us10y.csv rows',len(o),'range',o['obs_date'].min(),'->',o['obs_date'].max())"
    )
    return run([PY, "-c", code])


def cmd_preprocess() -> int:
    return run([PY, "-m", "preprocess.preprocess", "--xau", "data/XAUUSD_H1.csv",
                "--ext-dir", "ext/", "--out", "out/"])


def cmd_train() -> int:
    return run([PY, "models/train_experiments.py",
                "--features-a", "out/features_experiment_A.csv",
                "--features-b", "out/features_experiment_B.csv",
                "--out-a", "out/d1_train_A", "--out-b", "out/d1_train_B"])


def cmd_backtest() -> int:
    return run([PY, "backtest/run_backtest.py",
                "--features", "out/features_experiment_A.csv",
                "--predictions", "out/d1_train_A/oos_predictions.csv",
                "--out", "out/backtest"])


def cmd_evaluate() -> int:
    return run([PY, "scripts/fresh_holdout.py",
                "--features-a", "out/features_experiment_A.csv",
                "--features-b", "out/features_experiment_B.csv",
                "--out", "out/fresh_holdout"])


def cmd_predict() -> int:
    code = (
        "from inference.predictor import FrozenPredictor; "
        "p=FrozenPredictor('artifacts/frozen/v1'); "
        "r=p.predict('data/XAUUSD_H1.csv', ext_dir='ext/', equity=10000.0); "
        "print(r.to_json())"
    )
    return run([PY, "-c", code])


def cmd_dashboard() -> int:
    return run([PY, "-m", "streamlit", "run", "dashboard/app.py",
                "--server.port", "8507", "--server.headless", "true"])


def cmd_api() -> int:
    print("[api] Launching FastAPI backend on http://127.0.0.1:8000...")
    return run([PY, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload"])


def cmd_web() -> int:
    # 1. Check if backend is already running
    backend_running = False
    if is_port_in_use(8000):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                if resp.status == 200:
                    print("[web] FastAPI backend already running on port 8000 and healthy.")
                    backend_running = True
        except Exception:
            print("[web] WARNING: Port 8000 is occupied by an unresponsive process.")

    backend_proc = None
    if not backend_running:
        print("[web] Starting FastAPI backend on http://127.0.0.1:8000...")
        backend_proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"],
            cwd=str(ROOT),
        )

        # Wait for backend health
        print("[web] Waiting for backend to initialize...")
        for i in range(25):
            time.sleep(1)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                    if resp.status == 200:
                        print("[web] Backend healthy!")
                        break
            except Exception:
                if i == 24:
                    print("[web] ERROR: Backend failed to respond to /health in 25 seconds.")
                    if backend_proc:
                        backend_proc.terminate()
                    return 1

    # 2. Check npm command on Windows
    npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
    if not shutil.which(npm_cmd):
        # Fall back to npm
        npm_cmd = "npm"

    # Check node_modules
    frontend_dir = ROOT / "frontend"
    if not (frontend_dir / "node_modules").exists():
        print("[web] Installing frontend dependencies...")
        subprocess.run([npm_cmd, "install"], cwd=str(frontend_dir), check=True)

    # 3. Start React frontend
    frontend_running = False
    if is_port_in_use(5173):
        print("[web] Port 5173 is already in use; reusing existing frontend.")
        frontend_running = True

    frontend_proc = None
    if not frontend_running:
        print("[web] Starting React frontend on http://127.0.0.1:5173...")
        frontend_proc = subprocess.Popen(
            [npm_cmd, "run", "dev"],
            cwd=str(frontend_dir),
            shell=(sys.platform == "win32"),
        )
        time.sleep(2)

    print("\n" + "=" * 50)
    print("  DEXTER — AI Gold Trading Intelligence")
    print("=" * 50)
    print("  Frontend Web App:  http://127.0.0.1:5173")
    print("  Backend API:       http://127.0.0.1:8000")
    print("  API Docs (OpenAPI): http://127.0.0.1:8000/docs")
    print("=" * 50)
    print("  Press Ctrl+C to terminate services.\n")

    try:
        # Try opening browser
        webbrowser.open("http://127.0.0.1:5173")
    except Exception:
        pass

    try:
        while True:
            time.sleep(1)
            if backend_proc and backend_proc.poll() is not None:
                print(f"[web] Backend process exited unexpectedly with code {backend_proc.returncode}")
                break
            if frontend_proc and frontend_proc.poll() is not None:
                print(f"[web] Frontend process exited unexpectedly with code {frontend_proc.returncode}")
                break
    except KeyboardInterrupt:
        print("\n[web] Shutting down services...")
    finally:
        if backend_proc:
            backend_proc.terminate()
            try:
                backend_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                backend_proc.kill()
        if frontend_proc:
            frontend_proc.terminate()
            try:
                frontend_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                frontend_proc.kill()
        print("[web] Services stopped cleanly.")
    return 0


def cmd_mt5_check() -> int:
    code = (
        "import os, pathlib\n"
        "mt5_path = os.environ.get('MT5_PATH', 'C:/Program Files/MetaTrader 5/terminal64.exe')\n"
        "print('MT5 terminal path:', mt5_path, '| exists:', os.path.exists(mt5_path))\n"
        "try:\n"
        "    import MetaTrader5 as mt5\n"
        "    print('MetaTrader5 Python package: installed')\n"
        "    ok = mt5.initialize()\n"
        "    print('mt5.initialize():', ok)\n"
        "    if ok:\n"
        "        info = mt5.account_info()\n"
        "        print('account_info:', info)\n"
        "        mt5.shutdown()\n"
        "except Exception as e:\n"
        "    print('MetaTrader5 check error:', e)\n"
        "print('mt5/GoldRiskAwareEA.mq5 exists:', pathlib.Path('mt5/GoldRiskAwareEA.mq5').exists())\n"
    )
    return run([PY, "-c", code])


def cmd_test() -> int:
    return run([PY, "-m", "pytest", "tests/", "preprocess/test_gate1.py", "-v"])


COMMANDS = {
    "verify": cmd_verify, "collect": cmd_collect, "preprocess": cmd_preprocess,
    "train": cmd_train, "backtest": cmd_backtest, "evaluate": cmd_evaluate,
    "predict": cmd_predict, "dashboard": cmd_dashboard, "api": cmd_api,
    "web": cmd_web, "mt5-check": cmd_mt5_check, "test": cmd_test,
}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="AI Gold Trading FYP project CLI")
    ap.add_argument("command", choices=sorted(COMMANDS))
    args = ap.parse_args()
    sys.exit(COMMANDS[args.command]())


if __name__ == "__main__":
    main()
