"""
LongFact Environment: Long-form factuality evaluation using SAFE pipeline.

SAFE (Search-Augmented Factuality Evaluation) evaluates long-form responses by:
1. Decomposing responses into atomic facts
2. Verifying each fact with web search
3. Computing precision = supported_facts / relevant_facts
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import openai
import pandas as pd
from pydantic import BaseModel, Field

from openreward.environments import Environment, JSONObject, TextBlock, ToolOutput, tool


# Data loading with path checking (production vs development)
if Path("/orwd_data").exists():
    DATA_PATH = Path("/orwd_data")
else:
    DATA_PATH = Path(__file__).parent

tasks_df = pd.read_parquet(DATA_PATH / "longfact_data.parquet")
TASKS = tasks_df.to_dict(orient="records")


class TaskSpec(BaseModel):
    """Specification for a LongFact task."""
    task_id: str
    prompt: str
    question_type: str
    subject: str


class SubmitAnswerInput(BaseModel):
    """Input schema for submit_answer tool."""
    answer: str = Field(..., description="Your comprehensive factual answer to the question")


class LongFactEnvironment(Environment):
    """
    LongFact evaluation environment with SAFE pipeline.

    Evaluates long-form factual responses by:
    1. Decomposing into atomic facts
    2. Verifying each fact with web search
    3. Computing factual precision score
    """

    def __init__(self, task_spec: JSONObject, secrets: dict[str, str] = {}) -> None:
        super().__init__(task_spec)
        self.validated = TaskSpec.model_validate(task_spec)

        # API key from secrets (CRITICAL - no env var fallback)
        api_key = secrets.get("openai_api_key")
        if not api_key:
            raise ValueError("openai_api_key required in secrets")

        self.client = openai.AsyncClient(api_key=api_key)

    @classmethod
    def list_splits(cls) -> list[str]:
        """Return available splits."""
        return ["test"]

    @classmethod
    def list_tasks(cls, split: str) -> list[JSONObject]:
        """Return task specifications for the given split."""
        if split != "test":
            return []

        return [
            {
                "task_id": f"longfact_{i}",
                "prompt": task["prompt"],
                "question_type": task["question_type"],
                "subject": task["subject"]
            }
            for i, task in enumerate(TASKS)
        ]

    async def get_prompt(self) -> list[TextBlock]:
        """Return the task prompt."""
        return [TextBlock(
            type="text",
            text=f"""{self.validated.prompt}\n\nPlease answer the question using the submit_answer tool when ready."""
        )]

    @tool
    async def submit_answer(self, params: SubmitAnswerInput) -> ToolOutput:
        """
        Submit your answer for evaluation.

        Your answer will be evaluated using the SAFE pipeline:
        1. Decomposed into atomic facts
        2. Each fact verified with web search
        3. Precision score = supported facts / relevant facts
        """

        # Handle empty responses
        if not params.answer.strip():
            return ToolOutput(
                blocks=[TextBlock(
                    type="text",
                    text="Error: Empty response submitted. Please provide a comprehensive answer."
                )],
                metadata={"error": "empty_response"},
                reward=0.0,
                finished=True
            )

        # Run SAFE pipeline
        try:
            facts = await self._decompose_facts(params.answer)
            verdicts = await self._verify_facts(facts)
            metrics, reward = self._calculate_score(verdicts)
            display_text = self._format_results(facts, verdicts, metrics)

            return ToolOutput(
                blocks=[TextBlock(type="text", text=display_text)],
                metadata={
                    "facts": facts,
                    "verdicts": verdicts,
                    **metrics,
                    "precision": reward
                },
                reward=reward,
                finished=True
            )
        except Exception as e:
            # Graceful error handling
            return ToolOutput(
                blocks=[TextBlock(
                    type="text",
                    text=f"Error during evaluation: {str(e)}\n\nPlease try again or contact support."
                )],
                metadata={"error": str(e)},
                reward=0.0,
                finished=True
            )

    async def _decompose_facts(self, response: str) -> list[str]:
        """
        Decompose response into atomic facts using LLM.

        Args:
            response: The long-form response to decompose

        Returns:
            List of atomic fact strings
        """
        decomposition_prompt = f"""You are a fact decomposition expert. Break down the following response into atomic facts - individual claims that can be verified independently.

Each atomic fact should:
- Be a single, specific claim
- Be self-contained (understandable without context)
- Be verifiable through search

Original Question: {self.validated.prompt}

Response to decompose:
{response}

Return ONLY a valid JSON list of atomic facts, with no additional text:
["fact 1", "fact 2", "fact 3", ...]"""

        try:
            # Use gpt-5-mini for grading (per CLAUDE.md)
            completion = await self.client.chat.completions.create(
                model="gpt-5-mini",
                messages=[{"role": "user", "content": decomposition_prompt}]
            )

            response_text = completion.choices[0].message.content or ""

            # Extract JSON from response
            # Try to find JSON array in the response
            json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
            if json_match:
                facts = json.loads(json_match.group(0))
                if isinstance(facts, list) and len(facts) > 0:
                    return [str(f) for f in facts]

            # Fallback: treat entire response as single fact
            return [response.strip()]

        except Exception as e:
            # Error fallback: treat entire response as single fact
            return [response.strip()]

    async def _verify_facts(self, facts: list[str]) -> list[dict[str, Any]]:
        """
        Verify each fact with web search in parallel.

        Args:
            facts: List of atomic facts to verify

        Returns:
            List of verdict dicts with fact, verdict, and reasoning
        """
        # Run all fact verifications in parallel using asyncio.gather
        verification_tasks = [self._verify_single_fact(fact) for fact in facts]
        verdicts = await asyncio.gather(*verification_tasks)
        return list(verdicts)

    async def _verify_single_fact(self, fact: str) -> dict[str, Any]:
        """
        Verify a single fact using web search.

        Args:
            fact: Atomic fact to verify

        Returns:
            Dict with fact, verdict (SUPPORTED/NOT_SUPPORTED/IRRELEVANT), and reasoning
        """
        verification_prompt = f"""Verify if the following fact is supported by current information on the web.

Original Question: {self.validated.prompt}

Fact to verify: {fact}

First, determine if this fact is RELEVANT to answering the original question. If it's tangential or doesn't address the question, mark it IRRELEVANT.

If relevant, use web search to verify. Return your assessment in this exact format:

VERDICT: [SUPPORTED|NOT_SUPPORTED|IRRELEVANT]
REASONING: [brief explanation]"""

        try:
            # Use responses.create() with web_search tool
            response = await self.client.responses.create(
                model="gpt-5-mini",
                tools=[{"type": "web_search"}],
                input=[{"role": "user", "content": verification_prompt}]
            )

            # Extract response text from output
            response_text = ""
            for item in response.output:
                if hasattr(item, 'content'):
                    if isinstance(item.content, str):
                        response_text += item.content
                    elif isinstance(item.content, list):
                        for block in item.content:
                            if hasattr(block, 'text'):
                                response_text += block.text
                elif hasattr(item, 'text'):
                    response_text += item.text

            # Parse verdict and reasoning
            verdict_match = re.search(r'VERDICT:\s*(SUPPORTED|NOT_SUPPORTED|IRRELEVANT)', response_text, re.IGNORECASE)
            reasoning_match = re.search(r'REASONING:\s*(.+?)(?:\n\n|\n*$)', response_text, re.DOTALL | re.IGNORECASE)

            verdict = verdict_match.group(1).upper() if verdict_match else "NOT_SUPPORTED"
            reasoning = reasoning_match.group(1).strip() if reasoning_match else response_text.strip()

            return {
                "fact": fact,
                "verdict": verdict,
                "reasoning": reasoning
            }

        except Exception as e:
            # Conservative default: NOT_SUPPORTED on error
            return {
                "fact": fact,
                "verdict": "NOT_SUPPORTED",
                "reasoning": f"Error during verification: {str(e)}"
            }

    def _calculate_score(self, verdicts: list[dict[str, Any]]) -> tuple[dict[str, Any], float]:
        """
        Calculate SAFE metrics and precision score.

        Args:
            verdicts: List of verdict dicts

        Returns:
            Tuple of (metrics dict, precision score)
        """
        total_facts = len(verdicts)
        num_supported = sum(1 for v in verdicts if v["verdict"] == "SUPPORTED")
        num_not_supported = sum(1 for v in verdicts if v["verdict"] == "NOT_SUPPORTED")
        num_irrelevant = sum(1 for v in verdicts if v["verdict"] == "IRRELEVANT")

        relevant_facts = total_facts - num_irrelevant

        if relevant_facts > 0:
            precision = num_supported / relevant_facts
        else:
            precision = 0.0

        metrics = {
            "total_facts": total_facts,
            "num_supported": num_supported,
            "num_not_supported": num_not_supported,
            "num_irrelevant": num_irrelevant,
            "relevant_facts": relevant_facts
        }

        return metrics, precision

    def _format_results(self, facts: list[str], verdicts: list[dict[str, Any]], metrics: dict[str, Any]) -> str:
        """
        Format evaluation results for display.

        Args:
            facts: List of atomic facts
            verdicts: List of verdict dicts
            metrics: Computed metrics

        Returns:
            Formatted results string
        """
        lines = ["SAFE Evaluation Results", "=" * 50, ""]
        lines.append(f"Facts Extracted: {metrics['total_facts']}")
        lines.append("")
        lines.append("Fact-by-Fact Breakdown:")
        lines.append("-" * 50)

        for verdict in verdicts:
            if verdict["verdict"] == "SUPPORTED":
                symbol = "[✓]"
            elif verdict["verdict"] == "NOT_SUPPORTED":
                symbol = "[✗]"
            else:  # IRRELEVANT
                symbol = "[~]"

            lines.append(f"{symbol} {verdict['verdict']}: {verdict['fact']}")
            lines.append(f"    Reasoning: {verdict['reasoning']}")
            lines.append("")

        lines.append("-" * 50)
        lines.append("Summary:")
        lines.append(f"- Total Facts: {metrics['total_facts']}")
        lines.append(f"- Supported: {metrics['num_supported']}")
        lines.append(f"- Not Supported: {metrics['num_not_supported']}")
        lines.append(f"- Irrelevant: {metrics['num_irrelevant']}")
        lines.append("")

        if metrics['relevant_facts'] > 0:
            precision = metrics['num_supported'] / metrics['relevant_facts']
            lines.append(f"Precision (Supported / Relevant): {metrics['num_supported']}/{metrics['relevant_facts']} = {precision:.3f}")
        else:
            lines.append("Precision: N/A (no relevant facts)")
            precision = 0.0

        lines.append("")
        lines.append(f"Your SAFE score: {precision:.3f}")

        return "\n".join(lines)
