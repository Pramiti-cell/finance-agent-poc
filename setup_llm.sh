#!/usr/bin/env bash
# One-time setup of a FREE local LLM (Ollama) so the agents have a "brain".
# Run from the project folder:   bash setup_llm.sh
# Optional: choose another model:  bash setup_llm.sh llama3.2:3b
set -e
MODEL="${1:-qwen2.5:3b}"     # small model that is good at calling tools; ~2 GB download

if ! command -v zstd >/dev/null 2>&1; then
  echo ">> Installing zstd (needed to unpack Ollama)..."
  sudo apt-get update -qq && sudo apt-get install -y -qq zstd
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo ">> Installing Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
fi

if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo ">> Starting the Ollama server in the background..."
  nohup ollama serve > /tmp/ollama.log 2>&1 &
  sleep 5
fi

echo ">> Downloading model $MODEL (first time only)..."
ollama pull "$MODEL"

echo ">> Creating 'finance-agent' model with a larger context window (tool results need room)..."
printf 'FROM %s\nPARAMETER num_ctx 8192\nPARAMETER temperature 0\n' "$MODEL" > /tmp/finance-agent.Modelfile
ollama create finance-agent -f /tmp/finance-agent.Modelfile

[ -f .env ] || cp .env.example .env
sed -i 's/^LLM_PROVIDER=.*/LLM_PROVIDER=ollama/; s/^OLLAMA_MODEL=.*/OLLAMA_MODEL=finance-agent/' .env
echo
echo "Done. The agents now use the local LLM 'finance-agent' ($MODEL)."
echo "  Chat in the terminal:   python chat.py"
echo "  Or restart the dashboard and open 'Ask the decision agent'."
echo "If the Codespace was stopped and restarted, start the LLM again with:  nohup ollama serve > /tmp/ollama.log 2>&1 &"
