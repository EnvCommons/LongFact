"""
Test agent for LongFact environment using OpenAI Responses API.

This script runs a test evaluation on a single LongFact task using a language model.
"""

import asyncio
import json
import os

from openai import AsyncOpenAI
from openreward import AsyncOpenReward

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-5.2")
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]


async def main() -> None:
    # Initialize clients
    or_client = AsyncOpenReward()
    oai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

    # Get environment (use local server for testing)
    environment = or_client.environments.get(
        name="local/longfact",
        base_url="http://localhost:8080"
    )

    # Get tasks and tools
    tasks = await environment.list_tasks(split="test")
    tools = await environment.list_tools(format="openai")

    print(f"Found {len(tasks)} tasks")
    print()

    # Test with first task
    task = tasks[0]
    finished = False

    async with environment.session(task=task, secrets={"openai_api_key": OPENAI_API_KEY}) as session:
        # Get prompt
        prompt = await session.get_prompt()
        print("Prompt:")
        print(prompt[0].text if isinstance(prompt, list) else prompt)
        print()
        print("=" * 80)
        print()

        # Initialize conversation
        input_list = [{"role": "user", "content": prompt[0].text if isinstance(prompt, list) else prompt}]

        # Agent loop
        while not finished:
            # Get model response
            response = await oai_client.responses.create(
                model=MODEL_NAME,
                tools=tools,
                input=input_list,
            )

            print("Model response:")
            for item in response.output:
                if hasattr(item, 'content'):
                    if isinstance(item.content, str):
                        print(item.content)
                    elif isinstance(item.content, list):
                        for block in item.content:
                            if hasattr(block, 'text'):
                                print(block.text)

            # Process tool calls
            for item in response.output:
                if item.type == "function_call":
                    print(f"\nCalling tool: {item.name}")
                    print(f"Arguments: {item.arguments}")
                    print()

                    # Call the tool
                    tool_result = await session.call_tool(
                        item.name,
                        json.loads(str(item.arguments)),
                    )

                    finished = tool_result.finished

                    # Display tool output
                    print("Tool output:")
                    if tool_result.blocks:
                        print(tool_result.blocks[0].text)
                    print()
                    print(f"Reward: {tool_result.reward:.3f}")
                    print(f"Finished: {finished}")
                    print()

                    # Add tool result to conversation
                    input_list.append({
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": tool_result.blocks[0].text if tool_result.blocks else ""
                    })

                    if finished:
                        print("=" * 80)
                        print("EVALUATION COMPLETE!")
                        print("=" * 80)
                        break

            # If no tool call was made, break (shouldn't happen in normal flow)
            if not any(i.type == "function_call" for i in response.output):
                print("Warning: No tool call made by model. Ending evaluation.")
                break


if __name__ == "__main__":
    asyncio.run(main())
