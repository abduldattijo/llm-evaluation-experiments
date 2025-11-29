# LLM Evaluation Experiments for Towards Data Science Article

This repository contains two practical experiments demonstrating LLM observability and drift detection for a Towards Data Science article on evaluating LLMs in production.

## 📊 Experiments Overview

### 1. RAG Drift Experiment (`rag_drift_experiment.py`)
Demonstrates how retrieval drift impacts response quality, cost, and latency in a RAG system.

**What it shows:**
- Quality degradation when outdated/irrelevant documents are retrieved
- Cost increase from processing more tokens
- Latency impact
- Retrieval relevance scores

**Output:** Comparison table, publication-ready chart, detailed results

### 2. W&B Weave Observability Tutorial (`weave_observability_tutorial.py`)
Shows how to use Weights & Biases (Weave) for comprehensive LLM monitoring.

**What it shows:**
- Automatic trace logging for every LLM call
- Component-level observability (retrieval, generation, scoring)
- Drift detection over time (3-day simulation)
- Visual dashboards and metrics tracking

**Output:** Results file with dashboard URLs, screenshot guidance

## 🚀 Quick Start

### Prerequisites

You need API keys for:
1. **Anthropic** (for Claude) - Get at: https://console.anthropic.com/settings/keys
2. **W&B** (for tutorial #2 only) - Get at: https://wandb.ai/authorize

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Setup API Keys

**IMPORTANT:** Never hardcode API keys! Use environment variables:

```bash
# Required for both experiments
export ANTHROPIC_API_KEY='your-anthropic-key-here'

# Required only for Weave tutorial
export WANDB_API_KEY='your-wandb-key-here'
```

### Running the Experiments

**Experiment 1: RAG Drift**
```bash
python rag_drift_experiment.py
```

**Experiment 2: Weave Observability**
```bash
python weave_observability_tutorial.py
```

## 📁 Project Structure

```
llmeval/
├── rag_drift_experiment.py          # Experiment 1: RAG drift detection
├── weave_observability_tutorial.py  # Experiment 2: W&B Weave tutorial
├── requirements.txt                  # All dependencies
├── README.md                         # This file
├── WEAVE_TUTORIAL_SETUP.md          # Detailed Weave tutorial guide
├── .gitignore                        # Prevents committing secrets
│
├── documents_cache/                  # Auto-created: Cached documents
├── results.txt                       # Auto-created: Experiment 1 results
├── drift_impact_chart.png           # Auto-created: Experiment 1 chart
└── weave_tutorial_results.txt       # Auto-created: Experiment 2 results
```

## 💰 Expected Costs

**Experiment 1 (RAG Drift):** ~$0.01 - $0.02
- 2 generation calls
- 2 judge calls

**Experiment 2 (Weave Tutorial):** ~$0.03 - $0.05
- 6-8 generation calls
- 6-8 judge calls
- 3-day drift simulation

**Total for both:** ~$0.05 - $0.07

## 📖 Detailed Guides

- **Experiment 1 Details:** See inline documentation in `rag_drift_experiment.py`
- **Experiment 2 Details:** See `WEAVE_TUTORIAL_SETUP.md`

## 🎯 Using These Results in Your Article

### Experiment 1: RAG Drift
- Provides concrete evidence of drift impact
- Publication-ready chart for your article
- Quantifies cost vs. quality trade-off

**Article sections this supports:**
- Mini-Experiment (Section IV)
- Essential Production Monitoring Signals (Section V)

### Experiment 2: Weave Tutorial
- Shows practical implementation of monitoring
- Provides screenshots of real drift in dashboards
- Demonstrates end-to-end observability

**Article sections this supports:**
- Tutorial: Implementing LLM Observability (Section VII)
- The Continuous Evaluation Loop (Section III)

## 🔒 Security Best Practices

1. ✅ Use environment variables for API keys
2. ✅ Never hardcode secrets in code
3. ✅ Never commit API keys to Git
4. ✅ Rotate keys regularly
5. ✅ Revoke compromised keys immediately

The `.gitignore` file already excludes:
- API key files
- Experiment outputs
- Cache directories

## 🐛 Troubleshooting

### "API key not set" error
Make sure you've set the environment variable in your **current terminal session**:
```bash
echo $ANTHROPIC_API_KEY  # Should print your key
```

### Document fetching fails
- Check internet connection
- Try `python rag_drift_experiment.py --skip-cache`
- Script handles failures gracefully

### Weave initialization fails
- Check `WANDB_API_KEY` is set
- Try `wandb login` first
- Script will still run without Weave if needed

## 📸 Screenshots for Your Article

**From Experiment 1:**
- `drift_impact_chart.png` - Ready to use in article
- Console output showing metric comparisons

**From Experiment 2:**
Follow the screenshot guidance in `weave_tutorial_results.txt`:
1. Trace comparison (healthy vs. degraded)
2. Quality score trend over 3 days
3. Token consumption graph
4. Individual trace showing drift
5. Dashboard overview

## 📝 Citation

If using these experiments in your article:

```
LLM Evaluation Experiments
- RAG Drift Detection with Claude API
- W&B Weave Observability Tutorial
Demonstrates production monitoring for LLM systems
```

## 🤝 Contributing

These experiments are for your Towards Data Science article. Feel free to modify and extend them to suit your needs!

## 📄 License

Provided for educational and research purposes.

---

**Next Steps:**
1. Run both experiments
2. Collect the outputs and screenshots
3. Use the real data in your article
4. Share your insights with the data science community!

Happy experimenting! 🚀
