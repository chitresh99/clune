from dataclasses import dataclass
from typing import Literal, Protocol

Kind = Literal["text", "equation", "figure", "table"]


@dataclass
class Hit:
    paper_id: str
    page: int
    score: float
    kind: Kind
    content: str
    bbox: tuple[float, float, float, float] | None = None


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[Hit]: ...
