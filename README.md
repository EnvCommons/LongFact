# LongFact Environment

Long-form factuality evaluation using SAFE (Search-Augmented Factuality Evaluation) pipeline.

## Overview

LongFact evaluates AI-generated long-form responses by:
1. Decomposing responses into atomic facts
2. Verifying each fact with web search
3. Computing factual precision score

## Dataset

- **Source**: Google DeepMind LongFact benchmark
- **Size**: 2,280 tasks
- **Topics**: History, science, geography, culture, etc.
- **Question Types**: Concept, entity, generic

## Evaluation Method

**SAFE Pipeline**:
1. **Decomposition**: LLM extracts atomic facts from response
2. **Verification**: Each fact verified via web search
3. **Scoring**: Precision = supported_facts / relevant_facts

Facts marked IRRELEVANT (not addressing the question) are excluded from scoring.

## Usage

### Local Testing

```bash
# Start server
python server.py

# Test with agent (separate terminal)
export OPENAI_API_KEY=sk-...
python test_agent.py
```

### Docker

```bash
docker build -t longfact .
docker run -p 8080:8080 longfact
```

## Example Task

**Prompt**: "How did advancements in medical and health technologies during the 20th Century revolutionize healthcare?"

**Agent Response**: (Long-form answer with multiple claims)

**Evaluation**:
- Decomposes into 8-12 atomic facts
- Verifies each via web search
- Returns precision score (e.g., 0.85 = 85% supported)

## Requirements

- OpenAI API key (for LLM grading and web search)
- Python 3.11+

## License

Dataset: Google DeepMind (research use)
Environment: OpenReward
