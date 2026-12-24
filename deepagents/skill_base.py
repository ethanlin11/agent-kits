from pathlib import Path
from dotenv import load_dotenv
from deepagents import create_deep_agent
from deepagents.backends.filesystem import FilesystemBackend

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

backend = FilesystemBackend(
    root_dir="./deepagents/skill_test_project"
)  # Relative path of the host's working directory

agent = create_deep_agent(model="openai:auto", backend=backend, skills=["/skills/"])

result = agent.invoke(
    {"messages": [{"role": "user", "content": "What is LangGraph?"}]},
    config={"configurable": {"thread_id": "1"}},
)

print(result["messages"][-1].content)
