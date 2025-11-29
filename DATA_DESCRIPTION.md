# Data Description for LLM Evaluation Experiments

## Overview

Both experiments use **LangChain documentation** as the primary data source to demonstrate how retrieval drift impacts RAG (Retrieval-Augmented Generation) system performance. The choice of LangChain documentation is strategic because it's a real-world, actively maintained technical documentation that has undergone API changes over time.

## Why LangChain Documentation?

1. **Real-world relevance**: LangChain is a popular LLM framework with extensive documentation
2. **Version history**: GitHub history provides access to outdated documentation (v0.0.200)
3. **API evolution**: LangChain's API has evolved significantly, making it perfect for demonstrating "outdated information drift"
4. **Technical depth**: Complex enough to show quality degradation when wrong docs are retrieved
5. **Publicly accessible**: All documentation is freely available online

---

## Experiment 1: RAG Drift Experiment (`rag_drift_experiment.py`)

### Data Sources

#### 🟢 Healthy Document Pool (Current Documentation)

These are **live, up-to-date** documents fetched from the current LangChain website:

1. **Introduction**
   - URL: `https://python.langchain.com/docs/introduction/`
   - Content: Overview of LangChain framework, core concepts
   - Purpose: Provides general context about what LangChain is

2. **Expression Language (LCEL)**
   - URL: `https://python.langchain.com/docs/expression_language/`
   - Content: Modern LangChain syntax using the pipe operator (`|`)
   - Purpose: Shows current best practices for chain composition
   - Example code: `chain = prompt | model | output_parser`

3. **Chains Module**
   - URL: `https://python.langchain.com/docs/modules/chains/`
   - Content: Current documentation on creating and using chains
   - Purpose: Direct answer to the test query about creating chains

**Total Healthy Pool**: 3 documents, all current (2024-2025)

---

#### 🔴 Degraded Document Pool (Healthy + Outdated + Irrelevant)

The degraded pool includes **all healthy docs PLUS**:

4. **Outdated LangChain Docs (v0.0.200)**
   - URL: `https://raw.githubusercontent.com/langchain-ai/langchain/v0.0.200/docs/modules/chains.rst`
   - Content: OLD API from ~6-12 months ago
   - Why it causes drift:
     - Uses deprecated `LLMChain` class
     - References old import paths
     - Shows outdated code examples that no longer work
     - Recommends patterns that are now anti-patterns
   - Source type: `'outdated'`

5. **Blockchain Wikipedia**
   - URL: `https://en.wikipedia.org/wiki/Blockchain`
   - Content: General blockchain technology information
   - Why it's irrelevant:
     - Contains keyword "**chain**" (causes false retrieval matches)
     - Completely unrelated to LangChain framework
     - Adds noise to the retrieval context
   - Source type: `'irrelevant'`

6. **Database Index Wikipedia**
   - URL: `https://en.wikipedia.org/wiki/Database_index`
   - Content: Database indexing concepts
   - Why it's irrelevant:
     - Contains keyword "**index**" (false match with vector index concepts)
     - Not related to LLM chains or LangChain
     - Dilutes the quality of retrieved context
   - Source type: `'irrelevant'`

**Total Degraded Pool**: 6 documents (3 healthy + 1 outdated + 2 irrelevant)

---

### Document Processing

#### Web Scraping Process

```python
fetch_url_content(url) does:
1. Sends HTTP request with user-agent header
2. Handles two content types:
   - HTML pages: Parsed with BeautifulSoup
   - Raw text (GitHub): Direct text extraction
3. Cleans HTML:
   - Removes <script>, <style>, <nav>, <header>, <footer>
   - Strips navigation elements
   - Extracts main content text only
4. Truncates to 5000 characters (to avoid token limits)
5. Returns cleaned plain text
```

#### Caching Mechanism

- **Cache location**: `./documents_cache/documents.json`
- **Purpose**: Avoid repeated web scraping on multiple runs
- **Structure**:
  ```json
  {
    "url": {
      "content": "cleaned text...",
      "source_type": "healthy|outdated|irrelevant"
    }
  }
  ```
- **Override**: Use `--skip-cache` flag to force fresh fetches

---

### Embeddings

**Model**: `all-MiniLM-L6-v2` (sentence-transformers)
- **Dimension**: 384
- **Purpose**: Convert documents to vector embeddings for similarity search
- **Process**:
  1. Each document → 384-dimensional vector
  2. Query → 384-dimensional vector
  3. Cosine similarity → relevance scores

---

### Test Query

**Query**: `"How do I create a basic chain in LangChain? Provide a simple code example."`

**Why this query**:
- Directly relevant to the documentation
- Has a clear, correct answer in current docs
- Will retrieve outdated/irrelevant docs in degraded scenario
- Demonstrates clear quality degradation

---

### Retrieval Settings

#### Healthy Scenario
- **Top-k**: 3 documents
- **Expected retrieval**:
  - LCEL documentation (high relevance)
  - Chains module (high relevance)
  - Introduction (medium relevance)
- **Expected relevance scores**: 0.7 - 0.9

#### Degraded Scenario
- **Top-k**: 4 documents
- **Expected retrieval**:
  - Mix of current + outdated LangChain docs
  - Possibly irrelevant docs if keyword overlap is strong
- **Expected relevance scores**: 0.5 - 0.8 (lower average)

---

## Experiment 2: Weave Observability Tutorial (`weave_observability_tutorial.py`)

### Data Sources

This experiment uses **simplified mock documents** for faster execution and clearer demonstration:

#### 🟢 Healthy Documents (3 docs)

1. **LCEL Documentation (Mock)**
   ```python
   Content: "LangChain Expression Language (LCEL) is a declarative way to compose chains.
   Example code:
   from langchain.prompts import ChatPromptTemplate
   from langchain.chat_models import ChatAnthropic
   chain = prompt | model | output_parser
   result = chain.invoke({"topic": "AI"})"
   ```

2. **Chains Module (Mock)**
   ```python
   Content: "Chains in LangChain allow you to combine multiple components.
   The simplest chain uses the pipe operator (|):
   chain = prompt | llm | output_parser
   You can also use LLMChain for complex scenarios."
   ```

3. **Introduction (Mock)**
   ```python
   Content: "LangChain is a framework for developing applications powered by language models.
   It provides tools for prompt management, chains, agents, and memory."
   ```

#### 🔴 Degraded Documents (5 docs = Healthy + 2 more)

4. **Outdated LangChain (Mock)**
   ```python
   Content: "[OUTDATED v0.0.200] To create a chain, use the old API:
   from langchain import LLMChain
   from langchain.llms import OpenAI
   llm = OpenAI(temperature=0.9)
   chain = LLMChain(llm=llm, prompt=prompt_template)
   Note: This uses the deprecated API structure."
   ```

5. **Blockchain Wikipedia (Mock)**
   ```python
   Content: "Blockchain is a distributed ledger technology that maintains
   a continuously growing list of records called blocks. Each block contains
   a cryptographic hash of the previous block, creating a chain."
   ```

**Why mock data in Experiment 2**:
- Faster execution (no web scraping)
- Consistent results (no network dependencies)
- Focus on demonstrating Weave features, not data collection
- Simplified for tutorial purposes

---

## Data Quality Characteristics

### Healthy Documents
- ✅ **Accuracy**: Current, correct information
- ✅ **Relevance**: Directly answers the query
- ✅ **Consistency**: All docs use same API version
- ✅ **Code examples**: Working, tested code
- ✅ **Recency**: From 2024-2025 documentation

### Outdated Documents
- ⚠️ **Accuracy**: Was correct 6-12 months ago
- ⚠️ **API mismatch**: References deprecated classes
- ⚠️ **Code examples**: May not work with current LangChain
- ⚠️ **Confusion factor**: Contradicts current best practices

### Irrelevant Documents
- ❌ **Relevance**: Completely off-topic
- ❌ **Keyword overlap**: False matches on "chain", "index"
- ❌ **Noise injection**: Dilutes retrieval quality
- ❌ **Context pollution**: Forces LLM to process irrelevant info

---

## Expected Data Flow

### Healthy RAG Pipeline
```
User Query
  ↓
Embedding Model (all-MiniLM-L6-v2)
  ↓
Vector Similarity Search
  ↓
Top 3 Current Docs Retrieved (relevance: 0.8+)
  ↓
Claude API (with clean, current context)
  ↓
High-Quality Response (5/5 score)
```

### Degraded RAG Pipeline
```
User Query
  ↓
Embedding Model (all-MiniLM-L6-v2)
  ↓
Vector Similarity Search
  ↓
Top 4 Docs Retrieved (relevance: 0.6+)
  - Current docs
  - Outdated LangChain doc ⚠️
  - Blockchain wiki (noise) ❌
  ↓
Claude API (with conflicting/irrelevant context)
  ↓
Lower-Quality Response (3/5 score)
  - May include outdated code
  - May be confused by irrelevant info
  - Higher token consumption
```

---

## Metrics Collected from Data

For each retrieval:
1. **Document URL**
2. **Content snippet** (first 500 chars for logging)
3. **Source type** (`healthy`, `outdated`, `irrelevant`)
4. **Relevance score** (cosine similarity: 0.0-1.0)

For each generation:
5. **Input tokens** (context + query)
6. **Output tokens** (response length)
7. **Cost** (calculated from token counts)
8. **Latency** (milliseconds)
9. **Response text** (full LLM output)

For each evaluation:
10. **Quality score** (1-5 from LLM-as-judge)

---

## Data Statistics (Expected)

### Document Sizes
- **Healthy docs**: ~2000-4000 characters each (after cleaning)
- **Outdated doc**: ~1500 characters (raw text format)
- **Irrelevant docs**: ~3000-5000 characters (Wikipedia)

### Token Consumption
- **Healthy scenario**: ~800-900 input tokens
- **Degraded scenario**: ~1100-1300 input tokens
  - More docs retrieved
  - Irrelevant content adds tokens
  - Outdated examples increase length

### Embedding Dimensions
- **Vector size**: 384 dimensions per document
- **Total embeddings**:
  - Healthy: 3 × 384 = 1,152 values
  - Degraded: 6 × 384 = 2,304 values

---

## Data Limitations & Considerations

### Real-World Limitations

1. **Document staleness**: Current docs may update during the experiment
2. **Network dependency**: Requires internet for first fetch
3. **Wikipedia volatility**: Content can change frequently
4. **Token limits**: Documents truncated at 5000 chars

### Experimental Controls

1. **Caching**: Ensures consistent data across runs
2. **Temperature 0**: Deterministic LLM responses
3. **Fixed query**: Same question every time
4. **Same embedding model**: Consistent vector representations

### Why This Data Proves the Point

The data is designed to demonstrate **three types of real-world drift**:

1. **Temporal Drift**: Outdated LangChain docs represent knowledge decay
2. **Noise Injection**: Wikipedia docs simulate irrelevant retrieval
3. **Cost Impact**: More/longer docs = higher token costs

This mirrors production scenarios where:
- Documentation gets outdated
- Irrelevant docs slip into the knowledge base
- Retrieval quality degrades over time
- Costs increase without clear visibility

---

## Summary

| Aspect | Experiment 1 | Experiment 2 |
|--------|-------------|-------------|
| **Data Source** | Live web scraping | Mock/simplified |
| **Healthy Docs** | 3 current LangChain docs | 3 mock docs |
| **Degraded Docs** | +3 (outdated + irrelevant) | +2 (outdated + irrelevant) |
| **Caching** | Yes (local JSON) | No (in-memory) |
| **Embedding Model** | all-MiniLM-L6-v2 | all-MiniLM-L6-v2 |
| **Query** | Same fixed query | Same fixed query |
| **Purpose** | Prove drift exists | Show how to monitor it |

Both experiments use **realistic, production-like data** that demonstrates how subtle changes in retrieval can significantly impact LLM response quality and operational costs.
