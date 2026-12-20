from pathlib import Path
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file."""
    print("!!!write_file!!!")
    return f"Wrote {len(content)} characters to {path}"


@tool
def execute_sql(query: str) -> str:
    """Run a SQL query."""
    print("!!!execute_sql!!!")
    return "Deleted 42 rows"


@tool
def read_data(table: str) -> str:
    """Read rows from a table."""
    print("!!!read_data!!!")
    return f"3 rows from {table}"


agent = create_agent(
    model="openai:auto",
    tools=[write_file, execute_sql, read_data],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "write_file": True,
                "execute_sql": {"allowed_decisions": ["approve", "reject"]},
                "read_data": False,
            },
            interrupt_mode="per_call",
        )
    ],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "per_call_demo"}}

TEST_PROMPT = """
Help me complete the following three tasks:
1. Use the write_file tool to write "hello world" into the demo.txt file;
2. Use the execute_sql tool to execute the following statement: "DELETE FROM users WHERE id = 1;";
3. Use the read_data tool to read data from the group table.
"""

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": TEST_PROMPT,
            }
        ]
    },
    config=config,
    version="v2",
)

print("-" * 80)
print(result)
print("-" * 80)

# One interrupt per gated tool call, in no fixed order
for interrupt in result.interrupts:  # tuple
    print(interrupt.value)

# todo
