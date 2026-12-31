#!/bin/bash
# Saves one forecast of `lab perps` for yesterday's prices. No orders. The timer starts it every
# three hours, because this computer is not always on; once the forecast is there it does nothing.
set -euo pipefail
cd "$(dirname "$0")/../.."
home=var/perp-forecast
if grep -qs "\"day\": \"$(date -u -d yesterday +%F)\"" "$home/book.jsonl"; then
    exit 0
fi
"$PYTHON" -m bot.cli update-days --to "$home"  # 75: Binance has not published yesterday yet
"$PYTHON" -m lab perps log
