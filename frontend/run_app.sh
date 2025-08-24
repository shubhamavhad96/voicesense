#!/bin/bash
echo "🎙️ VoiceSense: Starting Streamlit App..."
echo "🌐 Opening browser at http://localhost:8501"
echo "🛑 Press Ctrl+C to stop the app"
echo ""

# Activate virtual environment and run Streamlit
cd "$(dirname "$0")"
cd ..
source backend/venv/bin/activate
cd frontend
streamlit run app.py
