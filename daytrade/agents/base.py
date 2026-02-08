from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

from daytrade.config import Config


@dataclass
class AgentContext:
    config: Config
    state: Dict[str, Any] = field(default_factory=dict)

    def put(self, key: str, value: Any) -> None:
        self.state[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)


class BaseAgent:
    name = "base"

    async def run(self, ctx: AgentContext) -> AgentContext:
        raise NotImplementedError
