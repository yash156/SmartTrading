#!/bin/bash
# TradingX — start the trading agent
# Usage: ./start.sh

cd "$(dirname "$0")"

echo ""
echo "========================================"
echo "  TradingX — NIFTY Options Trading Agent"
echo "========================================"
echo ""
echo "Market data : nsetools (live NSE index feed)"
echo "Session     : 09:20 – 14:30 IST"
echo ""

source venv/bin/activate
python main.py
