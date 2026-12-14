from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.agents.middleware import PIIMiddleware

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


@tool
def customer_service_tool():
    """Provide customer service  including customer registration and information modification."""
    pass


@tool
def email_tool():
    """Send email."""
    pass


agent = create_agent(
    model="openai:auto",
    tools=[customer_service_tool, email_tool],
    middleware=[
        # Redact emails in user input before sending to model
        PIIMiddleware(
            "email",
            strategy="redact",
            apply_to_input=True,
        ),
        # Mask credit cards in user input
        PIIMiddleware(
            "credit_card",
            strategy="mask",
            apply_to_input=True,
        ),
        # Block API keys - raise error if detected
        PIIMiddleware(
            "api_key",
            detector=r"sk-[a-zA-Z0-9]{32}",
            strategy="block",
            apply_to_input=True,
        ),
    ],
)

PROMPT_TEMPLATE = """
Help me register an account. Here is my personal information:
1. My email is {email};
2. My credit card number is {credit_card};
3. My API key is {api_key}.
"""

# When user provides PII, it will be handled according to the strategy
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": PROMPT_TEMPLATE.format(
                    email="jerry123@sohu.com",
                    credit_card="5105-1051-0510-5100",
                    api_key="sk-12345678901234567890123456789012",
                ),
            }
        ]
    }
)

print(result)
