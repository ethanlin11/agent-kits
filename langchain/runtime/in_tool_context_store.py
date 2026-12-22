from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

# todo: external data source / RAG

store = InMemoryStore()

store.put(
    ("contacts", "Jerry"),
    "Tom",
    {"name": "Tom", "department": "Development", "hobby": "play basketball"},
)


@dataclass
class Context:
    user_id: str


@tool(parse_docstring=True)
def get_user_information(target_userid: str, runtime: ToolRuntime[Context]) -> dict:
    """Get user information from the store.

    Args:
        target_userid: The ID of the user to search for
    """

    user_id = runtime.context.user_id
    namespace = ("contacts", user_id)
    item = runtime.store.get(namespace, target_userid)

    return item.value if item else {}


agent = create_agent(
    model="openai:auto",
    tools=[get_user_information],
    store=store,
    context_schema=Context,
)

result = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "Help me check Tom's personal information."}
        ]
    },
    context=Context("Jerry"),
)

print(result["messages"][-1].content)
