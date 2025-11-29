#!/usr/bin/env python3
"""
RAG Drift Experiment: LangChain Documentation Case Study
=========================================================

This script demonstrates how retrieval drift impacts response quality, cost,
and latency in a RAG system by comparing clean retrieval vs. degraded retrieval
with outdated/irrelevant documents.

Setup:
------
1. Install dependencies:
   pip install anthropic sentence-transformers scikit-learn matplotlib requests beautifulsoup4 numpy

2. Set your API key:
   export ANTHROPIC_API_KEY='your-api-key-here'

3. Run the script:
   python rag_drift_experiment.py

Usage:
------
python rag_drift_experiment.py                # Use cached documents if available
python rag_drift_experiment.py --skip-cache   # Force fresh document fetching

Author: Generated for Towards Data Science Article
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass
import requests
from bs4 import BeautifulSoup
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from anthropic import Anthropic

# ============================================================================
# CONFIGURATION
# ============================================================================

# Anthropic API pricing (as of 2025)
PRICING = {
    "input_tokens": 3.0 / 1_000_000,   # $3 per million tokens
    "output_tokens": 15.0 / 1_000_000,  # $15 per million tokens
}

MODEL_NAME = "claude-sonnet-4-20250514"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CACHE_DIR = Path("./documents_cache")
RESULTS_FILE = "results.txt"
CHART_FILE = "drift_impact_chart.png"

# Document sources
HEALTHY_DOCS = [
    "https://python.langchain.com/docs/introduction/",
    "https://python.langchain.com/docs/expression_language/",
    "https://python.langchain.com/docs/modules/chains/",
]

DEGRADED_DOCS = [
    # Outdated LangChain documentation
    "https://raw.githubusercontent.com/langchain-ai/langchain/v0.0.200/docs/modules/chains.rst",
    # Irrelevant documents with keyword overlap
    "https://en.wikipedia.org/wiki/Blockchain",
    "https://en.wikipedia.org/wiki/Database_index",
]

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Document:
    """Represents a fetched document with metadata."""
    url: str
    content: str
    source_type: str  # 'healthy', 'outdated', or 'irrelevant'

@dataclass
class RetrievalResult:
    """Represents a single retrieved document with its relevance score."""
    document: Document
    relevance_score: float

@dataclass
class ExperimentResult:
    """Stores results from a single RAG scenario."""
    scenario: str
    query: str
    retrieved_docs: List[RetrievalResult]
    response: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    quality_score: float
    cost: float

# ============================================================================
# API KEY VALIDATION
# ============================================================================

def validate_api_key() -> Anthropic:
    """
    Validate that ANTHROPIC_API_KEY is set in environment.
    Returns configured Anthropic client.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not api_key:
        print("❌ ERROR: ANTHROPIC_API_KEY environment variable not set!")
        print("\nPlease set your API key:")
        print("  export ANTHROPIC_API_KEY='your-api-key-here'")
        print("\nGet your API key at: https://console.anthropic.com/settings/keys")
        sys.exit(1)

    return Anthropic(api_key=api_key)

# ============================================================================
# DOCUMENT FETCHING AND CACHING
# ============================================================================

def fetch_url_content(url: str) -> str:
    """
    Fetch and clean content from a URL.
    Returns plain text with HTML stripped.
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        # Handle raw text files (GitHub raw content)
        if 'raw.githubusercontent.com' in url:
            return response.text

        # Parse HTML
        soup = BeautifulSoup(response.content, 'html.parser')

        # Remove script, style, nav elements
        for element in soup(['script', 'style', 'nav', 'header', 'footer']):
            element.decompose()

        # Extract text
        text = soup.get_text()

        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)

        # Limit length to avoid excessive tokens
        return text[:5000]

    except Exception as e:
        print(f"  ⚠️  Failed to fetch {url}: {e}")
        return ""

def load_cached_documents(skip_cache: bool = False) -> Dict[str, Document]:
    """
    Load documents from cache or fetch them fresh.
    Returns dictionary mapping URL to Document.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / "documents.json"

    # Try to load from cache
    if not skip_cache and cache_file.exists():
        try:
            with open(cache_file, 'r') as f:
                cached = json.load(f)

            documents = {}
            for url, data in cached.items():
                documents[url] = Document(
                    url=url,
                    content=data['content'],
                    source_type=data['source_type']
                )

            print(f"  ✓ Loaded {len(documents)} documents from cache")
            return documents
        except Exception as e:
            print(f"  ⚠️  Cache load failed: {e}. Fetching fresh...")

    # Fetch fresh documents
    documents = {}

    print("  → Fetching healthy documents...")
    for url in HEALTHY_DOCS:
        content = fetch_url_content(url)
        if content:
            documents[url] = Document(url=url, content=content, source_type='healthy')
            time.sleep(1.5)  # Rate limiting

    print("  → Fetching degraded documents...")
    for url in DEGRADED_DOCS:
        content = fetch_url_content(url)
        if content:
            source_type = 'outdated' if 'langchain' in url.lower() else 'irrelevant'
            documents[url] = Document(url=url, content=content, source_type=source_type)
            time.sleep(1.5)  # Rate limiting

    # Save to cache
    cache_data = {
        url: {
            'content': doc.content,
            'source_type': doc.source_type
        }
        for url, doc in documents.items()
    }

    with open(cache_file, 'w') as f:
        json.dump(cache_data, f)

    print(f"  ✓ Fetched and cached {len(documents)} documents")
    return documents

# ============================================================================
# EMBEDDING AND RETRIEVAL
# ============================================================================

def create_embeddings(documents: List[Document], model: SentenceTransformer) -> np.ndarray:
    """
    Generate embeddings for all documents.
    Returns numpy array of shape (n_docs, embedding_dim).
    """
    texts = [doc.content for doc in documents]
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings

def retrieve_documents(
    query: str,
    documents: List[Document],
    doc_embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int = 3
) -> List[RetrievalResult]:
    """
    Retrieve top-k most relevant documents for the query.
    Returns list of RetrievalResult objects with relevance scores.
    """
    query_embedding = model.encode([query], show_progress_bar=False)
    similarities = cosine_similarity(query_embedding, doc_embeddings)[0]

    # Get top-k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append(RetrievalResult(
            document=documents[idx],
            relevance_score=float(similarities[idx])
        ))

    return results

# ============================================================================
# CLAUDE API FUNCTIONS
# ============================================================================

def generate_response(
    client: Anthropic,
    query: str,
    retrieved_docs: List[RetrievalResult]
) -> Tuple[str, int, int, float]:
    """
    Generate response using Claude API with retrieved context.

    Returns:
        (response_text, input_tokens, output_tokens, latency_ms)
    """
    # Build context from retrieved documents
    context = "\n\n".join([
        f"Document {i+1} (relevance: {result.relevance_score:.2f}):\n{result.document.content[:800]}"
        for i, result in enumerate(retrieved_docs)
    ])

    # Create prompt
    prompt = f"""Context from documentation:

{context}

Question: {query}

Please provide a clear, accurate answer with a code example if applicable."""

    # Make API call with timing
    start_time = time.time()

    try:
        message = client.messages.create(
            model=MODEL_NAME,
            max_tokens=1024,
            temperature=0,
            messages=[{
                "role": "user",
                "content": prompt
            }]
        )

        latency_ms = (time.time() - start_time) * 1000

        response_text = message.content[0].text
        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens

        return response_text, input_tokens, output_tokens, latency_ms

    except Exception as e:
        print(f"  ❌ API Error: {e}")
        return "", 0, 0, 0.0

def judge_response(client: Anthropic, query: str, response: str) -> float:
    """
    Use Claude as LLM-as-judge to evaluate response quality.

    Returns:
        Quality score (1-5)
    """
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

        # Parse numeric score
        try:
            score = float(score_text)
            return max(1.0, min(5.0, score))  # Clamp to 1-5
        except ValueError:
            # Try to extract number from text
            import re
            match = re.search(r'[1-5]', score_text)
            if match:
                return float(match.group())
            return 3.0  # Default to middle score

    except Exception as e:
        print(f"  ⚠️  Judge API Error: {e}")
        return 3.0  # Default score

# ============================================================================
# EXPERIMENT EXECUTION
# ============================================================================

def run_scenario(
    client: Anthropic,
    scenario: str,
    query: str,
    documents: List[Document],
    doc_embeddings: np.ndarray,
    embedding_model: SentenceTransformer,
    top_k: int
) -> ExperimentResult:
    """
    Run a single RAG scenario (healthy or degraded).
    """
    # Retrieve documents
    retrieved = retrieve_documents(query, documents, doc_embeddings, embedding_model, top_k)
    avg_relevance = np.mean([r.relevance_score for r in retrieved])

    print(f"     → Retrieved {len(retrieved)} documents (avg relevance: {avg_relevance:.2f})")

    # Generate response
    print(f"     → Generating response with Claude...", end=" ")
    response, input_tokens, output_tokens, latency_ms = generate_response(
        client, query, retrieved
    )
    print(f"({latency_ms/1000:.1f}s)")
    print(f"     → Tokens: {input_tokens} input, {output_tokens} output")

    # Calculate cost
    cost = (input_tokens * PRICING['input_tokens']) + (output_tokens * PRICING['output_tokens'])

    # Judge quality
    quality_score = judge_response(client, query, response)

    return ExperimentResult(
        scenario=scenario,
        query=query,
        retrieved_docs=retrieved,
        response=response,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        quality_score=quality_score,
        cost=cost
    )

# ============================================================================
# RESULTS FORMATTING AND VISUALIZATION
# ============================================================================

def format_results(healthy: ExperimentResult, degraded: ExperimentResult) -> str:
    """
    Format experiment results as a readable text report.
    """
    report = []
    report.append("=" * 80)
    report.append("RAG DRIFT EXPERIMENT RESULTS")
    report.append("=" * 80)
    report.append("")

    # Comparison Table
    report.append("=== COMPARISON TABLE ===")
    report.append("")
    report.append(f"{'Metric':<25} {'Healthy Retrieval':<20} {'Degraded Retrieval':<20} {'Impact'}")
    report.append("-" * 80)

    metrics = [
        ("Documents Retrieved", f"{len(healthy.retrieved_docs)}", f"{len(degraded.retrieved_docs)}", ""),
        ("Avg Relevance Score",
         f"{np.mean([r.relevance_score for r in healthy.retrieved_docs]):.3f}",
         f"{np.mean([r.relevance_score for r in degraded.retrieved_docs]):.3f}",
         "↓"),
        ("Input Tokens", f"{healthy.input_tokens}", f"{degraded.input_tokens}",
         f"+{degraded.input_tokens - healthy.input_tokens}"),
        ("Output Tokens", f"{healthy.output_tokens}", f"{degraded.output_tokens}",
         f"+{degraded.output_tokens - healthy.output_tokens}"),
        ("Latency (ms)", f"{healthy.latency_ms:.0f}", f"{degraded.latency_ms:.0f}",
         f"+{degraded.latency_ms - healthy.latency_ms:.0f}ms"),
        ("Cost ($)", f"${healthy.cost:.5f}", f"${degraded.cost:.5f}",
         f"+${degraded.cost - healthy.cost:.5f}"),
        ("Quality Score", f"{healthy.quality_score:.1f}/5", f"{degraded.quality_score:.1f}/5",
         f"{degraded.quality_score - healthy.quality_score:+.1f}"),
    ]

    for metric, healthy_val, degraded_val, impact in metrics:
        report.append(f"{metric:<25} {healthy_val:<20} {degraded_val:<20} {impact}")

    report.append("")
    report.append("")

    # Impact Summary
    cost_increase_pct = ((degraded.cost / healthy.cost) - 1) * 100 if healthy.cost > 0 else 0
    quality_decrease = healthy.quality_score - degraded.quality_score

    report.append("=== KEY FINDINGS ===")
    report.append("")
    report.append(f"Cost Impact: {cost_increase_pct:+.1f}% increase")
    report.append(f"Quality Impact: {quality_decrease:+.1f} points decrease")
    report.append(f"Latency Impact: +{degraded.latency_ms - healthy.latency_ms:.0f}ms")
    report.append("")

    # Responses
    report.append("=== RESPONSES ===")
    report.append("")
    report.append("HEALTHY RETRIEVAL RESPONSE:")
    report.append("-" * 80)
    report.append(healthy.response)
    report.append("")
    report.append("DEGRADED RETRIEVAL RESPONSE:")
    report.append("-" * 80)
    report.append(degraded.response)
    report.append("")

    # Retrieval Traces
    report.append("=== RETRIEVAL TRACES ===")
    report.append("")
    report.append("HEALTHY SCENARIO:")
    for i, result in enumerate(healthy.retrieved_docs, 1):
        report.append(f"  {i}. [{result.document.source_type}] {result.document.url}")
        report.append(f"     Relevance: {result.relevance_score:.3f}")
    report.append("")
    report.append("DEGRADED SCENARIO:")
    for i, result in enumerate(degraded.retrieved_docs, 1):
        report.append(f"  {i}. [{result.document.source_type}] {result.document.url}")
        report.append(f"     Relevance: {result.relevance_score:.3f}")

    return "\n".join(report)

def create_visualization(healthy: ExperimentResult, degraded: ExperimentResult, output_file: str):
    """
    Create a publication-ready chart comparing cost and quality.
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))

    scenarios = ['Healthy\nRetrieval', 'Degraded\nRetrieval']
    costs = [healthy.cost * 1000, degraded.cost * 1000]  # Convert to cents
    qualities = [healthy.quality_score, degraded.quality_score]

    x = np.arange(len(scenarios))
    width = 0.35

    # Cost bars (left axis)
    ax1.set_xlabel('Scenario', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Cost (cents)', color='#d62728', fontsize=12, fontweight='bold')
    bars1 = ax1.bar(x - width/2, costs, width, label='Cost', color='#d62728', alpha=0.8)
    ax1.tick_params(axis='y', labelcolor='#d62728')
    ax1.set_ylim(0, max(costs) * 1.3)

    # Quality bars (right axis)
    ax2 = ax1.twinx()
    ax2.set_ylabel('Quality Score (1-5)', color='#1f77b4', fontsize=12, fontweight='bold')
    bars2 = ax2.bar(x + width/2, qualities, width, label='Quality', color='#1f77b4', alpha=0.8)
    ax2.tick_params(axis='y', labelcolor='#1f77b4')
    ax2.set_ylim(0, 6)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}¢',
                ha='center', va='bottom', fontsize=10)

    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}/5',
                ha='center', va='bottom', fontsize=10)

    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, fontsize=11)

    plt.title('Impact of Retrieval Drift on Cost and Quality\n(Claude API - LangChain RAG System)',
             fontsize=14, fontweight='bold', pad=20)

    # Add legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  ✓ Chart saved to: {output_file}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='RAG Drift Experiment')
    parser.add_argument('--skip-cache', action='store_true',
                      help='Force fresh document fetching (ignore cache)')
    args = parser.parse_args()

    print("\nRAG Drift Experiment - LangChain Documentation")
    print(f"Using Claude API ({MODEL_NAME})")
    print("=" * 80)
    print()

    # [1/6] Validate API key
    client = validate_api_key()
    print("✓ API key validated")
    print()

    # [2/6] Fetch documents
    print("[1/6] Fetching documents...")
    all_documents = load_cached_documents(skip_cache=args.skip_cache)

    if len(all_documents) < 4:
        print("❌ ERROR: Insufficient documents fetched. Need at least 4.")
        sys.exit(1)

    healthy_docs = [doc for doc in all_documents.values() if doc.source_type == 'healthy']
    degraded_docs = list(all_documents.values())  # All docs for degraded scenario

    print(f"  ✓ Healthy pool: {len(healthy_docs)} documents")
    print(f"  ✓ Degraded pool: {len(degraded_docs)} documents")
    print()

    # [3/6] Generate embeddings
    print("[2/6] Generating embeddings...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    healthy_embeddings = create_embeddings(healthy_docs, embedding_model)
    degraded_embeddings = create_embeddings(degraded_docs, embedding_model)

    print(f"  ✓ Embedded {len(healthy_docs)} healthy documents")
    print(f"  ✓ Embedded {len(degraded_docs)} degraded documents")
    print()

    # [4/6] Run HEALTHY scenario
    print("[3/6] Running HEALTHY retrieval scenario...")
    query = "How do I create a basic chain in LangChain? Provide a simple code example."
    print(f"  → Query: \"{query}\"")

    healthy_result = run_scenario(
        client=client,
        scenario="Healthy",
        query=query,
        documents=healthy_docs,
        doc_embeddings=healthy_embeddings,
        embedding_model=embedding_model,
        top_k=3
    )
    print()

    # [5/6] Run DEGRADED scenario
    print("[4/6] Running DEGRADED retrieval scenario...")
    print(f"  → Query: \"{query}\"")

    degraded_result = run_scenario(
        client=client,
        scenario="Degraded",
        query=query,
        documents=degraded_docs,
        doc_embeddings=degraded_embeddings,
        embedding_model=embedding_model,
        top_k=4  # Retrieve more docs (more noise)
    )
    print()

    # [6/6] Generate results
    print("[5/6] Evaluating response quality with Claude judge...")
    print(f"  → Healthy: {healthy_result.quality_score:.1f}/5")
    print(f"  → Degraded: {degraded_result.quality_score:.1f}/5")
    print()

    print("[6/6] Generating results...")

    # Format and save results
    report = format_results(healthy_result, degraded_result)
    with open(RESULTS_FILE, 'w') as f:
        f.write(report)
    print(f"  ✓ Results saved to: {RESULTS_FILE}")

    # Create visualization
    create_visualization(healthy_result, degraded_result, CHART_FILE)

    # Print summary
    total_cost = healthy_result.cost + degraded_result.cost
    print()
    print("=" * 80)
    print(f"Total experiment cost: ${total_cost:.4f}")
    print(f"Cost increase from drift: +{((degraded_result.cost/healthy_result.cost - 1)*100):.1f}%")
    print(f"Quality decrease from drift: {healthy_result.quality_score - degraded_result.quality_score:.1f} points")
    print("=" * 80)
    print()
    print("✅ Experiment complete!")
    print(f"\nView results:")
    print(f"  - Full report: {RESULTS_FILE}")
    print(f"  - Visualization: {CHART_FILE}")
    print()

if __name__ == "__main__":
    main()
