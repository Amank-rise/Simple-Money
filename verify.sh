#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
USER_ID="${USER_ID:-demo_user_$(date +%s)}"
SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

echo "==> 1. Checking if API is reachable at $BASE_URL..."
if ! curl -fsS "$BASE_URL/health" >/dev/null 2>&1; then
  echo "    Server not running — starting temporary uvicorn instance..."
  python -m uvicorn main:app --host 127.0.0.1 --port 8000 >/tmp/kuber_verify.log 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 30); do
    if curl -fsS "$BASE_URL/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
fi

curl -fsS "$BASE_URL/health"
echo -e "\n"

echo "==> 2. Asking conversational agent (POST /chat)..."
curl -fsS -X POST "$BASE_URL/chat" \
  -H "Content-Type: application/json" \
  -d "{\"user_id\":\"$USER_ID\",\"message\":\"How much gold can I buy for 500 rupees?\"}"
echo -e "\n"

echo "==> 3. Executing one-time purchase (POST /purchase — ₹333.33)..."
PURCHASE_KEY="verify-buy-${USER_ID}"
curl -fsS -X POST "$BASE_URL/purchase" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: $PURCHASE_KEY" \
  -d "{\"user_id\":\"$USER_ID\",\"amount_inr\":\"333.33\",\"simulate_price_outage\":false}"
echo -e "\n"

echo "==> 4. Replaying same Idempotency-Key (double-charge prevention)..."
curl -fsS -X POST "$BASE_URL/purchase" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: $PURCHASE_KEY" \
  -d "{\"user_id\":\"$USER_ID\",\"amount_inr\":\"333.33\",\"simulate_price_outage\":false}"
echo -e "\n"

echo "==> 5. Creating monthly SIP starting 2027-01-31 (month-end clamping test)..."
SIP_KEY="verify-sip-${USER_ID}"
SIP_JSON=$(curl -fsS -X POST "$BASE_URL/sip" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: $SIP_KEY" \
  -d "{\"user_id\":\"$USER_ID\",\"amount_inr\":\"100.00\",\"frequency\":\"monthly\",\"start_date\":\"2027-01-31\"}")
echo "$SIP_JSON"
echo ""

SIP_ID=$(echo "$SIP_JSON" | python -c "import sys, json; print(json.load(sys.stdin)['id'])")
echo "    Created SIP ID: $SIP_ID"

echo "==> 6. Executing 3 SIP instalments (2027-01-31 -> 2027-02-28 -> 2027-03-31)..."
for i in 1 2 3; do
  echo "    -- Instalment #$i --"
  curl -fsS -X POST "$BASE_URL/sip/$SIP_ID/execute" \
    -H "Content-Type: application/json" \
    -d "{}"
  echo ""
done

echo "==> 7. Fetching user ledger (GET /ledger/$USER_ID)..."
curl -fsS "$BASE_URL/ledger/$USER_ID"
echo -e "\n"

echo "==> 8. Fetching structured user journey logs (GET /logs/$USER_ID)..."
curl -fsS "$BASE_URL/logs/$USER_ID"
echo -e "\n"

echo "==> 9. Running automated pytest suite..."
python -m pytest -v

echo "==> All verification checks completed successfully."
