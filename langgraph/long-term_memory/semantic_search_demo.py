import os
from pathlib import Path
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langgraph.store.memory import InMemoryStore
from langgraph.graph import MessagesState, StateGraph, START
from langgraph.runtime import Runtime

env_path = Path(__file__).parent.parent.parent / ".env"

load_dotenv(dotenv_path=env_path)

model = init_chat_model("openai:auto")

# Create store with semantic search enabled
embeddings = init_embeddings(
    model=os.getenv("EMBEDDING_MODEL"),
    provider="openai",
    base_url=os.getenv("EMBEDDING_BASE_URL"),
    api_key=os.getenv("EMBEDDING_API_KEY"),
)
store = InMemoryStore(
    index={
        "embed": embeddings,
        "dims": int(os.getenv("EMBEDDING_MODEL_DIMS", "1024")),
    }
)

store.put(("Jerry", "memories"), "1", {"text": "I love cheese"})
store.put(("Jerry", "memories"), "2", {"text": "I am a writer"})


async def chat(state: MessagesState, runtime: Runtime):
    # Search based on user's last message
    items = await runtime.store.asearch(
        ("Jerry", "memories"), query=state["messages"][-1].content
    )
    memories = "\n".join(
        item.value["text"]
        for item in items
        if item.score is not None and item.score > 0.8
    )
    memories = f"## Memories of user\n{memories}" if memories else ""
    response = await model.ainvoke(
        [
            {"role": "system", "content": f"You are a helpful assistant.\n{memories}"},
            *state["messages"],
        ]
    )
    return {"messages": [response]}


builder = StateGraph(MessagesState)
builder.add_node(chat)
builder.add_edge(START, "chat")
graph = builder.compile(store=store)


async def main():
    stream = await graph.astream_events(
        {"messages": [{"role": "user", "content": "I'm hungry"}]},
        version="v3",
    )

    async for message in stream.messages:
        async for token in message.text:
            print(token, end="", flush=True)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
