#!/bin/bash
# Double-click to install everything and open NCLighthouse (macOS).
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
step() { printf "\n\033[1m==> %s\033[0m\n" "$1"; }

step "Python (via uv)"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -q -r requirements.txt || { echo "Package install failed. Check your internet and try again."; read -r; exit 1; }

step "Gemini API key"
if ! grep -q "^GEMINI_API_KEY=." .env 2>/dev/null; then
  read -r -p "Paste your Gemini API key and press Enter: " KEY
  echo "GEMINI_API_KEY=$KEY" > .env
fi
echo "Key is set in .env"

step "Starting NCLighthouse"
lsof -ti :8000 | xargs kill 2>/dev/null
(until curl -s localhost:8000/setup >/dev/null; do sleep 1; done; open http://localhost:8000) &
echo "Leave this window open while you use the app. Close it to stop."
.venv/bin/python -m uvicorn app:app --port 8000
