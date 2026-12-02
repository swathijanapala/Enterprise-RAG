from typing import TypedDict, List, Annotated
import operator


class AgentState(TypedDict):
    # Using Annotated with operator.add ensures that messages
    # are appended to the history rather than replaced.
    messages: Annotated[List[dict], operator.add]
    current_query: str
    documents: List[str]
    plan: List[str]
    status: str
    final_answer: str


def split_history(messages: List[dict]) -> tuple[str, str]:
    """
    Split the conversation into (history, latest_user_message).
    history is every message except the last one, as "User: ..." / "Assistant: ..." lines.
    """
    history = "".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}\n"
        for m in messages[:-1]
    )
    latest = messages[-1]["content"] if messages else ""
    return history, latest