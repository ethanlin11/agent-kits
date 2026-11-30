from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass
from langchain.chat_models import init_chat_model
from langchain_core.utils.uuid import uuid7
from langgraph.runtime import Runtime
from langgraph.graph import MessagesState, StateGraph, START
from langgraph.store.postgres import PostgresStore
from langgraph.checkpoint.postgres import PostgresSaver

env_path = Path(__file__).parent.parent.parent / ".env"

load_dotenv(dotenv_path=env_path)

model = init_chat_model("openai:auto")


@dataclass
class Context:
    user_id: str


def call_model(state: MessagesState, runtime: Runtime[Context]):
    # loading long-term memories
    user_id = runtime.context.user_id
    namespace = ("long-term memories sync", user_id)
    memories = runtime.store.search(namespace, query=str(state["messages"][-1].content))
    info = "\n".join([d.value["data"] for d in memories])
    system_msg = f"You are a helpful assistant talking to the user. User info: {info}"

    # Store new memories if the user asks the model to remember
    last_message = state["messages"][-1]
    if "remember" in last_message.content.lower():  # todo: complex case
        memory = "User name is Bob"
        runtime.store.put(namespace, str(uuid7()), {"data": memory})

    response = model.invoke(
        [{"role": "system", "content": system_msg}] + state["messages"]
    )
    return {"messages": response}


DB_URI = "postgresql://myuser:mypassword@localhost:5432/mydb?sslmode=disable"

# long-term memories and short-term memories are saved in PostgreSQL
with (
    PostgresStore.from_conn_string(DB_URI) as store,
    PostgresSaver.from_conn_string(DB_URI) as checkpointer,
):
    store.setup()
    checkpointer.setup()

    builder = StateGraph(MessagesState, context_schema=Context)
    builder.add_node(call_model)
    builder.add_edge(START, "call_model")

    graph = builder.compile(
        checkpointer=checkpointer,
        store=store,
    )

    # first session
    config = {"configurable": {"thread_id": "lt_m_s"}}
    stream = graph.stream_events(
        {"messages": [{"role": "user", "content": "Hi Remember: my name is Bob"}]},
        config,
        version="v3",
        context=Context(user_id="Bob"),
    )

    for snapshot in stream.values:
        print(snapshot)

    print("-" * 20)

    # second session
    config = {"configurable": {"thread_id": "lt_m_s_2"}}
    stream = graph.stream_events(
        {"messages": [{"role": "user", "content": "what is my name?"}]},
        config,
        version="v3",
        context=Context(user_id="Bob"),
    )

    for snapshot in stream.values:
        print(snapshot)
