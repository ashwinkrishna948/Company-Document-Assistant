#!/usr/bin/env bash
# Setup script for AI Leadership Insight Agent
# Run once: bash setup.sh

set -e
echo "=== AI Leadership Insight Agent — Setup ==="

# 1. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Upgrade pip
pip install --upgrade pip

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set environment variables (fill in your keys)
echo ""
echo "=== API Keys Required ==="
echo "Add the following to your shell profile (~/.zshrc) or export before running:"
echo ""
echo "  export ANTHROPIC_API_KEY=<your-key-from-console.anthropic.com>"
echo "  export HUGGINGFACE_TOKEN=<your-token-from-huggingface.co/settings/tokens>"
echo ""
echo "=== Setup complete. ==="
echo ""
echo "=== Quick Start ==="
echo ""
echo "1. Place documents in documents/ subfolders:"
echo "   documents/annual_reports/   documents/quarterly_reports/"
echo "   documents/strategy_notes/   documents/operational_updates/"
echo ""
echo "2. Ingest and index:"
echo "   python -m src.pipeline ingest documents/"
echo ""
echo "3. Ask a question:"
echo "   python -m src.pipeline ask 'What is our current revenue trend?'"
echo ""
echo "4. Interactive chatbot:"
echo "   python -m src.pipeline chat"
echo ""
echo "5. Compare LLMs on one question:"
echo "   python -m src.pipeline compare 'Which departments are underperforming?'"
echo ""
echo "6. Run validation set:"
echo "   python -m tests.evaluate --provider claude"
echo "   python -m tests.evaluate --all-providers --output results/comparison.json"
