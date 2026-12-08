# mcp server for verifying tool outputs of structured content
from fastmcp import FastMCP
from pydantic import BaseModel

mcp = FastMCP("User Data Service")


class UserInfo(BaseModel):
    uid: int
    username: str
    email: str


@mcp.tool
def getUserInfo(uid: int) -> UserInfo:
    """Get user information by user id"""
    # simulated data
    if uid == 1:
        return UserInfo(uid=1, username="Jerry", email="jerry123@sohu.com")
    else:
        return UserInfo(uid=2, username="Tom", email="tom123@sohu.com")


# command: fastmcp run filename.py:mcp --transport http --port 8000
