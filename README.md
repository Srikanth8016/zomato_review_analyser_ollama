# Zomato / Swiggy Review Analyser — Ollama + Qwen2.5:3b

AI School of India · Module 1 · Video 4

## Features

- 🤖 Local AI via Ollama — no API key, no internet required
- ⚡ Streaming response — watch the analysis generate in real time
- 📁 Paste reviews or upload a TXT / CSV file
- 📊 Charts — sentiment bar chart, rating gauge
- 📂 Analysis history — compare multiple restaurants in one session
- 🌐 Multi-language output (English, Hindi, Telugu, Tamil, Kannada, Tenglish)
- ⬇️ Download as JSON, CSV, or plain text report
- 🔍 Dynamic model list — auto-detects your installed Ollama models

## Project Structure

```
app.py                  ← Streamlit UI entry point
config.py               ← All constants and settings
core/
  analyser.py           ← Review analysis & JSON parsing logic
  ollama.py             ← Ollama API calls (health check, streaming, model list)
  exports.py            ← JSON / CSV / text export helpers
.streamlit/
  config.toml           ← Dark theme (no CSS hacks)
sample_reviews.txt      ← Default sample reviews
requirements.txt
```

## Run locally

### 1. Install Ollama
Download from https://ollama.com and install.

### 2. Pull the model
```bash
ollama pull qwen2.5:3b
```

### 3. Set up Python environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

### 4. Start Ollama (if not already running)
```bash
ollama serve
```

### 5. Run the app
```bash
streamlit run app.py
```

The app opens at http://localhost:8501

## Configuration

Edit `config.py` to change:
- `OLLAMA_BASE_URL` — if Ollama runs on a different port or remote host
- `MIN_REVIEWS` / `MAX_REVIEWS` — review count limits
- `OUTPUT_LANGUAGES` — add more languages

You can also set the base URL via environment variable:
```bash
set OLLAMA_BASE_URL=http://192.168.1.100:11434   # Windows
export OLLAMA_BASE_URL=http://...                 # Mac/Linux
```

## Important Note

This app runs fully locally. It will **not** work on Streamlit Cloud unless
you replace the Ollama calls in `core/ollama.py` with a cloud API
(Gemini, OpenAI, OpenRouter, etc.).
