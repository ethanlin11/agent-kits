from fastmcp import FastMCP

mcp = FastMCP("My Calculator Server")


@mcp.tool
def divide(a: float, b: float) -> float:
    """Divide a by b."""
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b


# command: fastmcp run filename.py:mcp --transport http --port 8000
