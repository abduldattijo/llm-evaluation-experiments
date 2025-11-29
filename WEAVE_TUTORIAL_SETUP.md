# W&B Weave Observability Tutorial - Setup Guide

This tutorial demonstrates how to use Weights & Biases (Weave) for comprehensive LLM observability, including automatic trace logging, drift detection, and quality monitoring.

## What This Tutorial Shows

Building on the RAG drift experiment, this tutorial demonstrates:

1. **Automatic Trace Logging** - Every LLM call captured with full context
2. **Component-Level Observability** - See retrieval, generation, and scoring steps separately
3. **Drift Detection** - Quality degradation over time (3-day simulation)
4. **Cost & Performance Tracking** - Tokens, costs, and latency automatically logged
5. **Visual Dashboards** - Explore traces and metrics in the W&B UI

## Prerequisites

You need two API keys:

1. **Anthropic API Key** (for Claude)
   - Get it at: https://console.anthropic.com/settings/keys

2. **Weights & Biases API Key**
   - Get it at: https://wandb.ai/authorize
   - Free for personal use and small teams

## Setup Instructions

### 1. Install Dependencies

Make sure you have the updated requirements (including weave):

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install weave anthropic sentence-transformers scikit-learn requests beautifulsoup4 numpy
```

### 2. Set Your API Keys

**IMPORTANT**: Use environment variables, never hardcode keys!

#### macOS/Linux:

```bash
export ANTHROPIC_API_KEY='your-anthropic-key-here'
export WANDB_API_KEY='your-wandb-key-here'
```

#### Windows (Command Prompt):

```cmd
set ANTHROPIC_API_KEY=your-anthropic-key-here
set WANDB_API_KEY=your-wandb-key-here
```

#### Windows (PowerShell):

```powershell
$env:ANTHROPIC_API_KEY="your-anthropic-key-here"
$env:WANDB_API_KEY="your-wandb-key-here"
```

### 3. Run the Tutorial

```bash
python weave_observability_tutorial.py
```

## What Happens During the Tutorial

The script will:

1. **Initialize Weave** - Creates a project called "llm-drift-monitoring"
2. **Run Healthy Scenario** - 2 queries with only current, relevant docs
3. **Run Degraded Scenario** - 2 queries including outdated/irrelevant docs
4. **Simulate 3-Day Drift** - Shows quality degradation over time
5. **Generate Results** - Creates detailed report with dashboard URLs

## Expected Output

```
W&B Weave Observability Tutorial - LLM Drift Monitoring
================================================================================

✓ Initialized Weave project: llm-drift-monitoring
✓ View traces at: https://wandb.ai/weave/llm-drift-monitoring

[1/4] Loading document pools...
  ✓ Healthy pool: 3 documents
  ✓ Degraded pool: 5 documents

[2/4] Creating instrumented RAG pipelines...
  ✓ Healthy pipeline ready (3 current docs)
  ✓ Degraded pipeline ready (5 docs including outdated/irrelevant)

[3/4] Running scenarios...
  Healthy Scenario:
    Run 1: Quality 5.0/5, Tokens 850
    Run 2: Quality 5.0/5, Tokens 850

  Degraded Scenario:
    Run 1: Quality 3.0/5, Tokens 1100
    Run 2: Quality 3.0/5, Tokens 1100

[4/4] Simulating drift over 3 days...
  Day 1: Quality 5.0/5, Avg Tokens 850
  Day 2: Quality 4.0/5, Avg Tokens 950
  Day 3: Quality 3.0/5, Avg Tokens 1100

✅ TUTORIAL COMPLETE!

Results saved to: weave_tutorial_results.txt
📊 Weave Dashboard: https://wandb.ai/weave/llm-drift-monitoring
```

## Expected Cost

The tutorial makes approximately:
- 6-8 generation calls (scenarios + drift simulation)
- 6-8 judge calls (quality evaluation)

**Estimated total cost: $0.03 - $0.05**

## Output Files

### weave_tutorial_results.txt

Contains:
- Comparison between healthy and degraded scenarios
- Drift progression over 3 days
- List of Weave features demonstrated
- Screenshot guidance for your article
- Next steps for analyzing the results

## Exploring the Weave Dashboard

After running the tutorial, open the Weave dashboard URL to explore:

### 1. Traces View
- Shows every RAG pipeline call
- Expand traces to see: query → retrieve → generate → judge
- Click on individual operations to see inputs/outputs
- **Key Insight**: Compare healthy vs. degraded traces side-by-side

### 2. Calls Table
- Searchable table of all operations
- Filter by operation type (@weave.op decorated functions)
- Sort by latency, cost, quality score
- Export to CSV for further analysis

### 3. Objects View
- See the RAGPipeline models you created
- View their configurations (doc_pool, top_k, etc.)
- Version tracking if you modify pipelines

### 4. Charts & Analytics
- Create custom charts for quality scores over time
- Token consumption trends
- Cost analysis
- Relevance score distributions

## Screenshots to Capture for Your Article

Follow the guidance in `weave_tutorial_results.txt` to capture:

1. **Trace Comparison** - Healthy vs. degraded side-by-side
2. **Quality Trend** - 3-day drift simulation
3. **Token Graph** - Cost increase visualization
4. **Trace Detail** - Showing the outdated document retrieved
5. **Dashboard Overview** - Full monitoring view

These screenshots will provide concrete evidence of how Weave catches drift in production.

## Troubleshooting

### "Weave initialization failed"

- Check that `WANDB_API_KEY` is set correctly
- Verify you're logged in: `wandb login`
- Try running `wandb login` and entering your API key when prompted

### "API key not set" error

- Make sure both environment variables are set in the **current terminal session**
- Test with: `echo $ANTHROPIC_API_KEY` and `echo $WANDB_API_KEY`

### Dashboard URL not showing

- The script will still run and generate results
- Check https://wandb.ai/ and look for the "llm-drift-monitoring" project
- It should appear in your workspace

### Rate limiting

- The script includes small delays between API calls
- If you hit rate limits, the script will handle errors gracefully
- You can re-run safely - it won't duplicate work

## Key Insights for Your Article

After completing this tutorial, you'll have concrete evidence that:

1. **Weave captures everything automatically**
   - No manual instrumentation beyond @weave.op() decorators
   - Every input, output, and intermediate step is logged

2. **Drift is visible in traces**
   - The degraded traces clearly show outdated/irrelevant docs
   - You don't need to guess - just look at the trace detail

3. **Quality degradation is tracked**
   - The 3-day simulation shows a clear downward trend
   - This is the "early warning system" production teams need

4. **Cost impact is quantified**
   - Token consumption automatically logged
   - Easy to see how drift = higher costs

5. **Component-level debugging**
   - When quality drops, you can pinpoint the cause
   - Is it retrieval? Generation? Both?
   - Weave shows you exactly where the problem is

## Using This in Your Article

This tutorial provides the practical foundation for Section VII in your article outline:

> **Tutorial: Implementing LLM Observability with Weights & Biases**

You can now write this section with real examples:
- "When we ran the healthy scenario, Weave showed an average quality of 5.0/5..."
- "The trace view clearly revealed that outdated documentation was being retrieved..."
- "Over the 3-day simulation, we observed quality degrade from 5.0 to 3.0..."

This moves your article from theoretical to practical - backed by real data!

## Next Steps

1. Run the tutorial
2. Explore the Weave dashboard
3. Capture the screenshots
4. Use the insights to write Section VII of your article
5. Include the trace screenshots as figures
6. Reference the specific metrics you observed

## Security Reminder

- **Never** commit API keys to Git
- Use environment variables only
- Rotate your keys regularly
- The `.gitignore` file already excludes sensitive files

---

Happy monitoring! 🚀
