from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.agents.middleware import HumanInTheLoopMiddleware, ToolCallRequest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


@tool
def write_file(filename: str, text: str) -> str:
    """Write text to the specified file."""
    target_path = Path(__file__).parent / filename
    try:
        with open(target_path, "a+", encoding="utf-8") as f:
            f.write(text)
        return f"Write file success. Text is written in {target_path}."
    except Exception as e:
        return f"Write file failed. Error: {e}"


@tool
def execute_sql(statement: str) -> str:
    """Execute SQL statement."""
    return f"SQL executed success: {statement}"


def writes_outside_workspace(request: ToolCallRequest) -> bool:
    """Pause writes to paths outside the workspace directory."""
    path = request.tool_call["args"].get("path", "")
    return not path.startswith("/workspace/")


def is_write_query(request: ToolCallRequest) -> bool:
    """Pause SQL that isn't a read-only SELECT."""
    statement = request.tool_call["args"].get("statement", "")
    return not statement.lstrip().upper().startswith("SELECT")


agent = create_agent(
    model="openai:auto",
    tools=[write_file, execute_sql],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "write_file": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "when": writes_outside_workspace,
                },
                "execute_sql": {
                    "allowed_decisions": ["approve", "reject"],
                    "when": is_write_query,
                },
            }
        )
    ],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "hitl_conditional_test"}}

# Verify: execute_sql

EXAMPLE_SQL = "select * from user;"
# EXAMPLE_SQL = "update user set age = 18 where name = 'jerry';"

# model proposes an action, then the middleware pauses execution and wait for a decision.
interrupt_result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": f"Execute the following SQL statement: {EXAMPLE_SQL}",
            }
        ]
    },
    config=config,
)

# human oversight
if interrupt_result.get("__interrupt__"):
    # batched mode
    action_requests = interrupt_result["__interrupt__"][0].value["action_requests"]
    target_tool = action_requests[0]["name"]  # str
    target_description = action_requests[0]["description"]  # str

    print("-" * 100)
    print(target_description)
    print("-" * 100)

    choice = input("Approve? ( y/n ): ").lower().strip()

    if choice == "y":
        result = agent.invoke(
            Command(resume={"decisions": [{"type": "approve"}]}),
            config=config,
        )
    elif choice == "n":
        result = agent.invoke(
            Command(
                resume={
                    "decisions": [
                        {
                            "type": "reject",
                            "message": f"User refused to execute {target_tool}",
                        }
                    ]
                }
            ),
            config=config,
        )

    print(result["messages"][-1].content)
else:
    print(interrupt_result["messages"][-1].content)
