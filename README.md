# Local LLM Benchmark

A comprehensive Python toolkit for benchmarking local Large Language Models (LLMs) via [Ollama](https://ollama.ai), with automated quality evaluation using OpenAI's GPT-4o-mini as a judge. Includes a Streamlit dashboard for interactive result analysis.

---

## Features

- **Performance Metrics**: Measures response time, tokens per second (TPS), CPU, RAM, GPU, and VRAM usage for each model and prompt.
- **Automated Quality Judging**: Uses GPT-4o-mini to rate model outputs on accuracy, coherence, instruction adherence, and hallucination.
- **Multi-Model Support**: Easily benchmark multiple local models (e.g., Llama3, Mistral, Gemma3) on a suite of diverse prompts.
- **CSV Export**: Results are saved to `benchmark_pro.csv` for further analysis.
- **Interactive Dashboard**: Visualize and compare results with the included Streamlit dashboard (`dashboard.py`).

---

## Prerequisites

- Python 3.13+
- [Ollama](https://ollama.ai) running locally (`http://localhost:11434`)
- NVIDIA GPU (optional, for GPU/VRAM monitoring)
- OpenAI API key (for quality evaluation)

---

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd local_benchmark
   ```

2. **Install dependencies**
   ```bash
   uv install
   ```

3. **Set up your OpenAI API key**
   - Create a `.env` file in the project root:
     ```
     OPENAI_API_KEY=sk-your-key-here
     ```
   - The key is loaded automatically using `python-dotenv`.

4. **Download the deisred LLM models with Ollama**
   - Ollama pull llama3
   - Ollama pull mistral
   - ...
---

## Configuration

Edit the configuration section in `bench.py` to select models, number of runs, and prompts:

```python
models = ["llama3", "mistral", "gemma3"]
RUNS = 3
WARMUP = 1
```

Prompt categories include: logic, math, coding, debug, summary, trap.

---

## Usage

### Run the Benchmark

```bash
uv run python bench.py
```

- Each model is warmed up, then benchmarked on all prompts.
- Outputs are judged by GPT-4o-mini.
- Results are saved to `benchmark_pro.csv`.

### Visualize Results

```bash
uv run streamlit run dashboard.py
```

- Filter, compare, and visualize model performance and quality interactively.

---

## Output

- **benchmark_pro.csv**: Contains metrics for each model and prompt:
  - Response time, tokens/sec, CPU/RAM/GPU/VRAM usage
  - Quality scores: accuracy, coherence, adherence, hallucination

---

## Project Structure

```
.
├── bench.py              # Main benchmarking script
├── dashboard.py          # Streamlit dashboard for results
├── pyproject.toml        # Project dependencies
├── .env                  # OpenAI API key (not in repo)
├── output/
│   └── benchmark_pro.csv # Benchmark results
└── README.md             # Project documentation
```

---

## Dependencies

- `openai` - OpenAI API client
- `requests` - HTTP requests
- `numpy` - Numerical computing
- `psutil` - System monitoring
- `python-dotenv` - Loads environment variables
- `streamlit`, `pandas`, `matplotlib` (for dashboard)

---

## Notes

- Ensure Ollama is running before starting the benchmark.
- GPU monitoring requires an NVIDIA GPU and `nvidia-smi`.
- The judge model (GPT-4o-mini) incurs minimal OpenAI API costs.
- Results are cumulative; each run appends to the CSV.

---

## License

MIT

