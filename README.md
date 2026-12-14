# EV Charging Station Routing Assistant (`ev-charging-router-agent`)

Single-agent LLM assistant that recommends electric vehicle charging stations in Istanbul (Kadıköy & Beşiktaş) based on location (place name or `lat, lon` coordinates), socket compatibility, operational status, and dynamic user preferences.

## Setup Instructions

1. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure environment (optional)**
   Copy `.env.example` to `.env` if you want to override the Ollama endpoint or model:
   ```bash
   cp .env.example .env
   ```

3. **Start Ollama & pull the local model**
   Install Ollama from https://ollama.com, ensure it is running (`ollama serve`), and pull the default model:
   ```bash
   ollama pull qwen2.5:3b
   ollama pull qwen2.5:7b
   ```
   *(~1.9 GB, no thinking-token overhead, reliable tool calling on CPU. Or set a free Groq/Gemini OpenAI-compatible endpoint in `.env` for faster runs.)*

4. **Generate the synthetic dataset (already committed in `data/`)**
   ```bash
   python data/generate_data.py
   ```

## Running the Live Demo UI

- **Interactive web demo (requires Ollama running or cloud endpoint in `.env`):**
  ```bash
  streamlit run app.py
  ```

## Running Tests & Evaluation

- **Unit tests (no LLM / Ollama required):**
  ```bash
  python -m unittest discover -s tests -v
  ```

- **Full 23-scenario agent & baseline evaluation (requires Ollama running):**
  Open and run all cells in `tests/run_eval.ipynb` (writes `tests/eval_results.csv`).

- **Quick interactive test in Python:**
  ```python
  from src.agent import EVRoutingAgent
  agent = EVRoutingAgent()
  print(agent.run_turn("I'm U-001 at Moda, Kadıköy. Find the best charger.")["reply"])
  ```

## Project Documentation
- [Architecture & Workflow](docs/architecture.md)
- [Data Dictionary & Scope](docs/data_dictionary.md)
- [Ranking Rules & Scoring](docs/ranking_rules.md)
- [Technical Report (template for final results & contributions)](docs/technical_report.md)
