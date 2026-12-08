from pathlib import Path
from dotenv import load_dotenv
from langchain.mcp import MCPAdapter
from langchain.agents import create_agent
from langchain.messages import ToolMessage

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


async def run_agent_structured(server) -> dict:
    async with MCPAdapter(server) as adapter:
        tools = await adapter.list_tools()
        agent = create_agent("openai:auto", tools)
        result = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Help me check the user information for id 1.",
                    }
                ]
            }
        )

    # The adapter sets `artifact` only when the tool return structured
    # content, so a non-None artifact always carrier `structured_content`.
    for message in result["messages"]:
        if isinstance(message, ToolMessage) and message.artifact is not None:
            structured = message.artifact["structured_content"]
            print(f"Structured Content: {structured}")
            print(f"-- Type: {type(structured)}")
            print(f"Content for LLM: {message.content[0]['text']}")
            print(f"-- Type: {type(message.content[0]['text'])}")

    return result


if __name__ == "__main__":
    import asyncio

    result = asyncio.run(
        run_agent_structured("http://127.0.0.1:8000/mcp")
    )  # transport: HTTP
    print("AI response: ", result["messages"][-1].content)

# command: python filename.py
