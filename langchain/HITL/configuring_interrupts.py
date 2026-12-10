from pathlib import Path
from dotenv import load_dotenv
import datetime
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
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
    return f"SQL executed: {statement}"


@tool
def get_time() -> str:
    """Get real-time time."""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return now


agent = create_agent(
    model="openai:auto",
    tools=[write_file, execute_sql, get_time],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "write_file": True,  # All decisions(approve, edit, reject, respond) allowed
                "execute_sql": {
                    "allowed_decisions": ["approve", "reject"]
                },  # No editing allowed
                "get_time": False,  # Safe operation, no approval needed
            },
            # Prefix for interrupt messages - combined with tool name and args to form the full message
            # e.g., "Tool execution pending approval: execute_sql with query='DELETE FROM...'"
            # Individual tools can override this by specifying a "description" in their interrupt config
            description_prefix="Tool execution pending approval",
        ),
    ],
    # Human-in-the-loop requires checkpointing to handle interrupts.
    # In production, use a persistent checkpointer like AsyncPostgresSaver or MongoDBSaver
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "hitl_test"}}

# Verify: write_file

TARGET_FILE = "test.txt"
EXAMPLE_TEXT = "A text used for human-in-the-loop demo."

# model proposes an action, then the middleware pauses execution and wait for a decision.
interrupt_result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": f"Write the following text into the {TARGET_FILE}: {EXAMPLE_TEXT}",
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
    target_args = action_requests[0]["args"]  # dict
    target_description = action_requests[0]["description"]  # str

    print("-" * 100)
    print(target_description)
    print("-" * 100)

    choice = input("Approve? ( y/n/e ): ").lower().strip()

    if choice == "y":
        result = agent.invoke(
            Command(resume={"decisions": [{"type": "approve"}]}),
            config=config,
        )
    elif choice == "e":
        new_text = input("Please input new text content: ")
        result = agent.invoke(
            Command(
                resume={
                    "decisions": [
                        {
                            "type": "edit",
                            "edited_action": {
                                "name": target_tool,
                                "args": {
                                    **target_args,
                                    "text": new_text,
                                },
                            },
                        }
                    ]
                }
            ),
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

    # todo: respond

print(result["messages"][-1].content)
