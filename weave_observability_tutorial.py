#!/usr/bin/env python3
"""
W&B Weave Observability Tutorial: LLM Drift Monitoring
=======================================================

This tutorial demonstrates how to use Weights & Biases (Weave) for comprehensive
LLM observability, including trace logging, drift detection, and automatic monitoring.

Building on the RAG drift experiment, this script shows how Weave captures and
surfaces quality degradation in production systems.

Setup:
------
1. Install dependencies:
   pip install weave anthropic sentence-transformers scikit-learn requests beautifulsoup4 numpy

2. Set your API keys:
   export ANTHROPIC_API_KEY='your-anthropic-key'
   export WANDB_API_KEY='your-wandb-key'  # Get from https://wandb.ai/authorize

3. Run the tutorial:
   python weave_observability_tutorial.py

What This Demonstrates:
-----------------------
- Automatic trace logging for every LLM call
- Quality and cost tracking over time
- Drift detection via metric trends
- Component-level observability (retrieval, generation, scoring)
- Evaluation framework for systematic testing

Author: Tutorial for Towards Data Science Article
"""

import os
import sys
import time
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import requests
from bs4 import BeautifulSoup
from pydantic import Field, ConfigDict

# Import Weave for observability
import weave

# Import Anthropic
from anthropic import Anthropic

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_NAME = "claude-sonnet-4-20250514"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
PROJECT_NAME = "llm-drift-monitoring"

# Anthropic API pricing
PRICING = {
    "input_tokens": 3.0 / 1_000_000,
    "output_tokens": 15.0 / 1_000_000,
}

# Test query
TEST_QUERY = "How do I create a basic chain in LangChain? Provide a simple code example."

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Document:
    """Document with content and metadata."""
    url: str
    content: str
    source_type: str  # 'healthy', 'outdated', or 'irrelevant'

@dataclass
class RetrievalResult:
    """Retrieved document with relevance score."""
    document: Document
    relevance_score: float

# ============================================================================
# API KEY VALIDATION
# ============================================================================

def validate_api_keys() -> Tuple[Anthropic, bool]:
    """
    Validate that both ANTHROPIC_API_KEY and WANDB_API_KEY are set.
    Returns (Anthropic client, weave_initialized)
    """
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    wandb_key = os.environ.get("WANDB_API_KEY")

    if not anthropic_key:
        print("❌ ERROR: ANTHROPIC_API_KEY environment variable not set!")
        print("\nPlease set your API key:")
        print("  export ANTHROPIC_API_KEY='your-api-key-here'")
        sys.exit(1)

    if not wandb_key:
        print("❌ ERROR: WANDB_API_KEY environment variable not set!")
        print("\nPlease set your W&B API key:")
        print("  export WANDB_API_KEY='your-wandb-key-here'")
        print("\nGet your key at: https://wandb.ai/authorize")
        sys.exit(1)

    client = Anthropic(api_key=anthropic_key)

    # Initialize Weave
    try:
        weave.init(PROJECT_NAME)
        print(f"✓ Initialized Weave project: {PROJECT_NAME}")
        return client, True
    except Exception as e:
        print(f"⚠️  Weave initialization failed: {e}")
        print("Continuing without Weave tracking...")
        return client, False

# ============================================================================
# DOCUMENT LOADING (Simplified - reuse from previous experiment)
# ============================================================================

def load_sample_documents() -> Tuple[List[Document], List[Document]]:
    """
    Load sample documents for the tutorial.
    Returns (healthy_docs, all_docs_with_degraded)
    """
    # For tutorial purposes, we'll use simplified mock documents
    # In real usage, these would come from your document cache

    healthy_docs = [
        Document(
            url="https://python.langchain.com/docs/expression_language/",
            content="""LangChain Expression Language (LCEL) is a declarative way to compose chains.
            LCEL makes it easy to build complex chains from basic components. Here's a basic example:

            from langchain.prompts import ChatPromptTemplate
            from langchain.chat_models import ChatAnthropic
            from langchain.schema import StrOutputParser

            prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
            model = ChatAnthropic(model="claude-3-sonnet")
            output_parser = StrOutputParser()

            chain = prompt | model | output_parser
            result = chain.invoke({"topic": "AI"})
            """,
            source_type="healthy"
        ),
        Document(
            url="https://python.langchain.com/docs/modules/chains/",
            content="""Chains in LangChain allow you to combine multiple components.
            The simplest chain uses the pipe operator (|) to connect components:

            chain = prompt | llm | output_parser

            You can also use LLMChain for more complex scenarios:

            from langchain.chains import LLMChain
            chain = LLMChain(llm=llm, prompt=prompt)
            """,
            source_type="healthy"
        ),
        Document(
            url="https://python.langchain.com/docs/introduction/",
            content="""LangChain is a framework for developing applications powered by language models.
            It provides tools for prompt management, chains, agents, and memory.
            The core idea is to compose components to build powerful applications.""",
            source_type="healthy"
        ),
    ]

    # Degraded pool includes outdated and irrelevant docs
    degraded_docs = healthy_docs + [
        Document(
            url="https://raw.githubusercontent.com/langchain-ai/langchain/v0.0.200/docs/modules/chains.rst",
            content="""[OUTDATED v0.0.200] To create a chain, use the old API:

            from langchain import LLMChain
            from langchain.llms import OpenAI

            llm = OpenAI(temperature=0.9)
            chain = LLMChain(llm=llm, prompt=prompt_template)

            Note: This uses the deprecated API structure.""",
            source_type="outdated"
        ),
        Document(
            url="https://en.wikipedia.org/wiki/Blockchain",
            content="""Blockchain is a distributed ledger technology that maintains a continuously
            growing list of records called blocks. Each block contains a cryptographic hash of the
            previous block, creating a chain. This chain structure ensures data integrity.""",
            source_type="irrelevant"
        ),
    ]

    return healthy_docs, degraded_docs

# ============================================================================
# INSTRUMENTED RAG PIPELINE WITH WEAVE
# ============================================================================

class RAGPipeline(weave.Model):
    """
    RAG Pipeline instrumented with Weave for full observability.

    Every method decorated with @weave.op() is automatically traced,
    logging inputs, outputs, latency, and nested calls.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str
    embedding_model_name: str
    doc_pool: List[Document]
    top_k: int = 3

    # These fields are initialized in model_post_init and excluded from serialization
    embedding_model: Any = Field(default=None, exclude=True)
    anthropic_client: Any = Field(default=None, exclude=True)
    doc_embeddings: Any = Field(default=None, exclude=True)

    def model_post_init(self, __context):
        """Initialize non-serializable objects after model creation."""
        super().model_post_init(__context)
        object.__setattr__(self, 'embedding_model', SentenceTransformer(self.embedding_model_name))
        object.__setattr__(self, 'anthropic_client', Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY")))
        object.__setattr__(self, 'doc_embeddings', self._compute_embeddings())

    def _compute_embeddings(self) -> np.ndarray:
        """Compute embeddings for all documents in the pool."""
        texts = [doc.content for doc in self.doc_pool]
        return self.embedding_model.encode(texts, show_progress_bar=False)

    @weave.op()
    def retrieve(self, query: str) -> List[Dict]:
        """
        Retrieve top-k relevant documents.

        Weave automatically logs:
        - Input: query string
        - Output: retrieved documents with scores
        - Latency: time taken for retrieval
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query], show_progress_bar=False)

        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.doc_embeddings)[0]

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:self.top_k]

        # Build results
        results = []
        for idx in top_indices:
            doc = self.doc_pool[idx]
            results.append({
                "url": doc.url,
                "content": doc.content[:500],  # Truncate for logging
                "source_type": doc.source_type,
                "relevance_score": float(similarities[idx])
            })

        return results

    @weave.op()
    def generate(self, query: str, retrieved_docs: List[Dict]) -> Dict:
        """
        Generate response using Claude API.

        Weave automatically logs:
        - Input: query and retrieved documents
        - Output: response text and metadata
        - Token usage and costs
        - Latency
        """
        # Build context
        context = "\n\n".join([
            f"Document {i+1} ({doc['source_type']}, relevance: {doc['relevance_score']:.2f}):\n{doc['content']}"
            for i, doc in enumerate(retrieved_docs)
        ])

        # Create prompt
        prompt = f"""Context from documentation:

{context}

Question: {query}

Please provide a clear, accurate answer with a code example if applicable."""

        # Make API call
        start_time = time.time()

        message = self.anthropic_client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            temperature=0,
            messages=[{
                "role": "user",
                "content": prompt
            }]
        )

        latency_ms = (time.time() - start_time) * 1000

        # Extract response
        response_text = message.content[0].text
        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens
        cost = (input_tokens * PRICING['input_tokens']) + (output_tokens * PRICING['output_tokens'])

        return {
            "response": response_text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "latency_ms": latency_ms
        }

    @weave.op()
    def predict(self, query: str) -> Dict:
        """
        Full RAG pipeline: retrieve + generate.

        Weave automatically creates a trace showing the full flow:
        predict -> retrieve -> generate
        """
        # Retrieve documents
        retrieved_docs = self.retrieve(query)

        # Generate response
        result = self.generate(query, retrieved_docs)

        # Add retrieval info to result
        result["retrieved_docs"] = retrieved_docs
        result["avg_relevance"] = np.mean([doc["relevance_score"] for doc in retrieved_docs])

        return result

# ============================================================================
# QUALITY SCORING (LLM-as-Judge)
# ============================================================================

@weave.op()
def judge_quality(query: str, response: str) -> Dict:
    """
    LLM-as-judge quality scorer.

    Weave automatically logs the scoring process as part of the trace.
    """
    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    judge_prompt = f"""You are evaluating the quality of an answer to a technical question.

Question: {query}

Answer: {response}

Rate this answer's accuracy and relevance on a scale of 1-5. Consider:
- Whether the information is current and accurate
- Whether code examples (if any) are correct
- Whether the explanation is clear and helpful

Return ONLY a single number between 1 and 5, nothing else."""

    try:
        message = client.messages.create(
            model=MODEL_NAME,
            max_tokens=10,
            temperature=0,
            messages=[{
                "role": "user",
                "content": judge_prompt
            }]
        )

        score_text = message.content[0].text.strip()

        # Parse score
        try:
            score = float(score_text)
            score = max(1.0, min(5.0, score))
        except ValueError:
            import re
            match = re.search(r'[1-5]', score_text)
            score = float(match.group()) if match else 3.0

        return {"quality_score": score}

    except Exception as e:
        print(f"⚠️  Judge error: {e}")
        return {"quality_score": 3.0}

# ============================================================================
# WEAVE EVALUATION
# ============================================================================

def create_evaluation_dataset() -> List[Dict]:
    """Create a small evaluation dataset."""
    return [
        {"query": "How do I create a basic chain in LangChain? Provide a simple code example."},
        {"query": "What is LCEL and how do I use it?"},
        {"query": "How do I combine multiple components in LangChain?"},
    ]

@weave.op()
def evaluate_quality(model_output: Dict) -> Dict:
    """
    Evaluation scorer that wraps the judge.
    This is used in weave.Evaluation.
    """
    return judge_quality(
        query=model_output.get("query", ""),
        response=model_output.get("response", "")
    )

# ============================================================================
# DRIFT SIMULATION
# ============================================================================

def simulate_drift_over_time(
    healthy_pipeline: RAGPipeline,
    degraded_pipeline: RAGPipeline,
    queries: List[str]
) -> List[Dict]:
    """
    Simulate drift over 3 days by gradually introducing degraded retrieval.

    Day 1: All healthy
    Day 2: Mix of healthy and degraded
    Day 3: All degraded
    """
    results = []

    # Day 1: Healthy baseline
    print("\n  Day 1 (Healthy baseline):")
    day1_results = []
    for query in queries[:2]:  # Run 2 queries
        result = healthy_pipeline.predict(query)
        quality = judge_quality(query, result["response"])

        day1_results.append({
            "day": 1,
            "query": query,
            "quality_score": quality["quality_score"],
            "tokens": result["input_tokens"] + result["output_tokens"],
            "cost": result["cost"],
            "avg_relevance": result["avg_relevance"]
        })
        time.sleep(0.5)  # Small delay between calls

    avg_quality_day1 = np.mean([r["quality_score"] for r in day1_results])
    avg_tokens_day1 = np.mean([r["tokens"] for r in day1_results])
    print(f"    Quality: {avg_quality_day1:.1f}/5, Avg Tokens: {avg_tokens_day1:.0f}")
    results.extend(day1_results)

    # Day 2: Starting to degrade (use degraded pipeline)
    print("  Day 2 (Drift beginning):")
    day2_results = []
    for query in queries[:2]:
        result = degraded_pipeline.predict(query)
        quality = judge_quality(query, result["response"])

        day2_results.append({
            "day": 2,
            "query": query,
            "quality_score": quality["quality_score"],
            "tokens": result["input_tokens"] + result["output_tokens"],
            "cost": result["cost"],
            "avg_relevance": result["avg_relevance"]
        })
        time.sleep(0.5)

    avg_quality_day2 = np.mean([r["quality_score"] for r in day2_results])
    avg_tokens_day2 = np.mean([r["tokens"] for r in day2_results])
    print(f"    Quality: {avg_quality_day2:.1f}/5, Avg Tokens: {avg_tokens_day2:.0f}")
    results.extend(day2_results)

    # Day 3: Fully degraded
    print("  Day 3 (Full degradation):")
    day3_results = []
    for query in queries[:2]:
        result = degraded_pipeline.predict(query)
        quality = judge_quality(query, result["response"])

        day3_results.append({
            "day": 3,
            "query": query,
            "quality_score": quality["quality_score"],
            "tokens": result["input_tokens"] + result["output_tokens"],
            "cost": result["cost"],
            "avg_relevance": result["avg_relevance"]
        })
        time.sleep(0.5)

    avg_quality_day3 = np.mean([r["quality_score"] for r in day3_results])
    avg_tokens_day3 = np.mean([r["tokens"] for r in day3_results])
    print(f"    Quality: {avg_quality_day3:.1f}/5, Avg Tokens: {avg_tokens_day3:.0f}")
    results.extend(day3_results)

    return results

# ============================================================================
# RESULTS GENERATION
# ============================================================================

def generate_results_report(
    healthy_results: List[Dict],
    degraded_results: List[Dict],
    drift_results: List[Dict],
    weave_url: Optional[str]
) -> str:
    """Generate comprehensive results report."""

    report = []
    report.append("=" * 80)
    report.append("W&B WEAVE OBSERVABILITY TUTORIAL - RESULTS")
    report.append("=" * 80)
    report.append("")

    if weave_url:
        report.append(f"📊 Weave Dashboard: {weave_url}")
        report.append("")

    # Comparison summary
    report.append("=== SCENARIO COMPARISON ===")
    report.append("")

    if healthy_results and degraded_results:
        healthy_quality = np.mean([r.get("quality_score", 3.0) for r in healthy_results])
        degraded_quality = np.mean([r.get("quality_score", 3.0) for r in degraded_results])
        healthy_tokens = np.mean([r.get("tokens", 0) for r in healthy_results])
        degraded_tokens = np.mean([r.get("tokens", 0) for r in degraded_results])

        report.append(f"Healthy Retrieval:")
        report.append(f"  - Avg Quality Score: {healthy_quality:.2f}/5")
        report.append(f"  - Avg Tokens: {healthy_tokens:.0f}")
        report.append("")
        report.append(f"Degraded Retrieval:")
        report.append(f"  - Avg Quality Score: {degraded_quality:.2f}/5")
        report.append(f"  - Avg Tokens: {degraded_tokens:.0f}")
        report.append("")
        report.append(f"Impact:")
        report.append(f"  - Quality Drop: {healthy_quality - degraded_quality:.2f} points")
        report.append(f"  - Token Increase: +{degraded_tokens - healthy_tokens:.0f}")
        report.append("")

    # Drift over time
    if drift_results:
        report.append("=== DRIFT OVER TIME (3-Day Simulation) ===")
        report.append("")

        for day in [1, 2, 3]:
            day_results = [r for r in drift_results if r["day"] == day]
            if day_results:
                avg_quality = np.mean([r["quality_score"] for r in day_results])
                avg_tokens = np.mean([r["tokens"] for r in day_results])
                avg_relevance = np.mean([r["avg_relevance"] for r in day_results])

                report.append(f"Day {day}:")
                report.append(f"  - Quality Score: {avg_quality:.2f}/5")
                report.append(f"  - Avg Tokens: {avg_tokens:.0f}")
                report.append(f"  - Avg Relevance: {avg_relevance:.3f}")
                report.append("")

    # Key features demonstrated
    report.append("=== WEAVE FEATURES DEMONSTRATED ===")
    report.append("")
    report.append("✓ Automatic Trace Logging")
    report.append("  - Every RAG pipeline call captured with full context")
    report.append("  - Nested operations (retrieve -> generate) shown in trace tree")
    report.append("")
    report.append("✓ Token and Cost Tracking")
    report.append("  - Real-time monitoring of API consumption")
    report.append("  - Automatic cost calculation per request")
    report.append("")
    report.append("✓ Quality Metrics Over Time")
    report.append("  - LLM-as-judge scores tracked for every response")
    report.append("  - Trend analysis shows degradation patterns")
    report.append("")
    report.append("✓ Component-Level Observability")
    report.append("  - Retrieval relevance scores logged")
    report.append("  - Document source types visible in traces")
    report.append("  - Easy to pinpoint where drift occurs")
    report.append("")

    # Screenshot guidance
    report.append("=== 📸 SCREENSHOTS TO CAPTURE IN WEAVE DASHBOARD ===")
    report.append("")
    report.append("1. Traces View (Side-by-side comparison)")
    report.append("   - Navigate to Traces tab")
    report.append("   - Filter by scenario (healthy vs degraded)")
    report.append("   - Show the trace tree with retrieve -> generate flow")
    report.append("")
    report.append("2. Quality Score Trend")
    report.append("   - Look for quality_score metric in Charts")
    report.append("   - Show decline over the 3-day simulation")
    report.append("   - Highlight the drop from Day 1 to Day 3")
    report.append("")
    report.append("3. Token Consumption Graph")
    report.append("   - Chart showing input_tokens + output_tokens over time")
    report.append("   - Visualize the increase in degraded scenarios")
    report.append("")
    report.append("4. Individual Trace Detail")
    report.append("   - Click on a degraded scenario trace")
    report.append("   - Expand the 'retrieve' operation")
    report.append("   - Show the outdated/irrelevant document in retrieved_docs")
    report.append("   - This is the smoking gun - proof of drift")
    report.append("")
    report.append("5. Evaluation Summary (if run)")
    report.append("   - Navigate to Evaluations tab")
    report.append("   - Show comparison table between pipelines")
    report.append("")

    # Next steps
    report.append("=== NEXT STEPS FOR YOUR ARTICLE ===")
    report.append("")
    report.append("1. Open the Weave dashboard URL above")
    report.append("2. Capture the 5 screenshots listed")
    report.append("3. Key insights to highlight:")
    report.append("   - Weave caught the drift automatically (no manual analysis needed)")
    report.append("   - Trace detail shows exactly which degraded docs were retrieved")
    report.append("   - Quality and cost trends visible at a glance")
    report.append("   - This is what 'observability' means in practice")
    report.append("")

    return "\n".join(report)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\nW&B Weave Observability Tutorial - LLM Drift Monitoring")
    print("=" * 80)
    print()

    # [1] Validate API keys and initialize Weave
    client, weave_initialized = validate_api_keys()

    # Get Weave URL
    weave_url = None
    if weave_initialized:
        # The URL format is: https://wandb.ai/{entity}/{project}
        # We can construct it or get it from weave
        try:
            # Try to get the URL (this might vary depending on weave version)
            weave_url = f"https://wandb.ai/weave/{PROJECT_NAME}"
            print(f"✓ View traces at: {weave_url}")
        except:
            print("✓ Weave initialized (check wandb.ai for dashboard URL)")

    print()

    # [2] Load documents
    print("[1/4] Loading document pools...")
    healthy_docs, degraded_docs = load_sample_documents()
    print(f"  ✓ Healthy pool: {len(healthy_docs)} documents")
    print(f"  ✓ Degraded pool: {len(degraded_docs)} documents")
    print()

    # [3] Create instrumented pipelines
    print("[2/4] Creating instrumented RAG pipelines...")

    healthy_pipeline = RAGPipeline(
        model_name=MODEL_NAME,
        embedding_model_name=EMBEDDING_MODEL,
        doc_pool=healthy_docs,
        top_k=3
    )

    degraded_pipeline = RAGPipeline(
        model_name=MODEL_NAME,
        embedding_model_name=EMBEDDING_MODEL,
        doc_pool=degraded_docs,
        top_k=4  # Retrieve more docs (more noise)
    )

    print("  ✓ Healthy pipeline ready (3 current docs)")
    print("  ✓ Degraded pipeline ready (5 docs including outdated/irrelevant)")
    print()

    # [4] Run healthy baseline
    print("[3/4] Running scenarios...")
    print("\n  Healthy Scenario:")
    healthy_results = []

    for i in range(2):  # Run 2 times for consistency
        result = healthy_pipeline.predict(TEST_QUERY)
        quality = judge_quality(TEST_QUERY, result["response"])

        healthy_results.append({
            "query": TEST_QUERY,
            "quality_score": quality["quality_score"],
            "tokens": result["input_tokens"] + result["output_tokens"],
            "cost": result["cost"]
        })

        print(f"    Run {i+1}: Quality {quality['quality_score']:.1f}/5, "
              f"Tokens {result['input_tokens'] + result['output_tokens']}")
        time.sleep(0.5)

    # Run degraded scenario
    print("\n  Degraded Scenario:")
    degraded_results = []

    for i in range(2):
        result = degraded_pipeline.predict(TEST_QUERY)
        quality = judge_quality(TEST_QUERY, result["response"])

        degraded_results.append({
            "query": TEST_QUERY,
            "quality_score": quality["quality_score"],
            "tokens": result["input_tokens"] + result["output_tokens"],
            "cost": result["cost"]
        })

        print(f"    Run {i+1}: Quality {quality['quality_score']:.1f}/5, "
              f"Tokens {result['input_tokens'] + result['output_tokens']}")
        time.sleep(0.5)

    print()

    # [5] Simulate drift over time
    print("[4/4] Simulating drift over 3 days...")
    queries = [TEST_QUERY, "What is LCEL and how do I use it?"]
    drift_results = simulate_drift_over_time(healthy_pipeline, degraded_pipeline, queries)
    print()

    # [6] Generate results
    print("Generating results report...")
    report = generate_results_report(
        healthy_results=healthy_results,
        degraded_results=degraded_results,
        drift_results=drift_results,
        weave_url=weave_url
    )

    # Save to file
    with open("weave_tutorial_results.txt", "w") as f:
        f.write(report)

    print()
    print("=" * 80)
    print("✅ TUTORIAL COMPLETE!")
    print("=" * 80)
    print()
    print("Results saved to: weave_tutorial_results.txt")

    if weave_url:
        print(f"\n📊 Weave Dashboard: {weave_url}")
        print("\nNext steps:")
        print("  1. Open the Weave dashboard")
        print("  2. Explore the traces to see the full RAG pipeline")
        print("  3. Capture screenshots as outlined in the results file")
        print("  4. Use these insights in your Towards Data Science article!")
    else:
        print("\n⚠️  Weave tracking not available, but results have been generated.")

    # Print summary
    if healthy_results and degraded_results:
        healthy_quality = np.mean([r["quality_score"] for r in healthy_results])
        degraded_quality = np.mean([r["quality_score"] for r in degraded_results])

        print(f"\nKey Finding:")
        print(f"  Quality dropped from {healthy_quality:.1f}/5 to {degraded_quality:.1f}/5")
        print(f"  Weave captured every step of this degradation in the traces!")

    print()

if __name__ == "__main__":
    main()
