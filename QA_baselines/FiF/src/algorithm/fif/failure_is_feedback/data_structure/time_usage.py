from dataclasses import dataclass





@dataclass
class TimeUsage:
    
    # Set to ms
    TIME_MULTIPLIER: int = 1_000
    
    """
    Execution time measurements (in seconds) for an agent step.
    """

    embedding:          float = 0.0
    vector_searching:   float = 0.0
    llm_reasoning:      float = 0.0


    def __iadd__(self, other: "TimeUsage") -> "TimeUsage":
        if other is None:
            return self
        if other.embedding is not None:
            self.embedding += other.embedding
        if other.vector_searching is not None:
            self.vector_searching += other.vector_searching
        if other.llm_reasoning is not None:
            self.llm_reasoning += other.llm_reasoning
        return self


    def __add__(self, other: "TimeUsage") -> "TimeUsage":
        if other is None:
            return TimeUsage(
                embedding=self.embedding,
                vector_searching=self.vector_searching,
                llm_reasoning=self.llm_reasoning,
            )
        aggregated = TimeUsage(
            embedding=self.embedding,
            vector_searching=self.vector_searching,
            llm_reasoning=self.llm_reasoning,
        )
        aggregated += other
        return aggregated


    def to_dict(self):
        return {
            "embedding": float(self.embedding),
            "vector_searching": float(self.vector_searching),
            "llm_reasoning": float(self.llm_reasoning),
        }
