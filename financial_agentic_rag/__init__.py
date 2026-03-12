"""Bootstrap package for the financial agentic RAG analyst."""

from .agent import RootAgent, root_agent
from .config import AppSettings

__all__ = ["AppSettings", "RootAgent", "root_agent"]
