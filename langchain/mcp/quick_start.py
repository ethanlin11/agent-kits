from pathlib import Path
from dotenv import load_dotenv
from langchain.mcp import MCPAdapter
from langchain.agents import create_agent

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


async def main():
    async with MCPAdapter("https://docs.langchain.com/mcp") as adapter:
        tools = await adapter.list_tools()
        agent = create_agent("openai:auto", tools)
        return await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "How do I add short-term memory to a LangChain agent?",
                    }
                ]
            }
        )


if __name__ == "__main__":
    import asyncio

    result = asyncio.run(main())
    print(result["messages"][-1].content)
