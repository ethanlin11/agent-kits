from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_tavily import TavilySearch
from langgraph.types import Command

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

web_search_tool = TavilySearch(
    max_results=2,
    include_answer="advanced",
    include_raw_content="markdown",
)


@tool(parse_docstring=True)
def send_email(email: str, content: str):
    """Send email

    Args:
        email: Email address, for example "jerryandtom@sohu.com"
        content: Email content
    """
    return "The email has been sent successfully."


agent = create_agent(
    model="openai:auto",
    tools=[web_search_tool, send_email],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                # Require approval for sensitive operations
                "send_email": True,
                # Auto-approve safe operations
                web_search_tool.name: False,
            }
        )
    ],
    # Persist the state across interrupts
    checkpointer=InMemorySaver(),
)

# Human-in-the-loop requires a thread ID for persistence
config = {"configurable": {"thread_id": "guardrails_hitl"}}

# Agent will pause and wait for approval before executing sensitive tools
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Send an email to jerryandtom@sohu.com with the following content: Hello World!",
            }
        ]
    },
    config=config,
)

result = agent.invoke(
    Command(resume={"decisions": [{"type": "approve"}]}),
    config=config,  # Same thread ID to resume the paused conversation
)
