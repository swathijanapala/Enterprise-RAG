import time

import logfire
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from app.config import settings
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node


# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)

# 3. Define the Edges & Routing Logic
def route_planner(state: AgentState):
    """
    Routes the workflow based on the planner's decision.
    """
    if state["current_query"] == "CONVERSATIONAL":
        return "small_talk"
    if state["current_query"] == "OFF_TOPIC":
        return "off_topic"
    return "technical"

workflow.set_entry_point("planner")


# Conditional Edge: Planner -> Router -> (Retriever OR Responder)
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "technical": "retriever",
        "small_talk": "responder",
        "off_topic": "responder"   # skip retrieval; responder returns a fixed refusal
    }
)


workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)


# --- MEMORY ---
# The checkpointer stores each conversation by 'thread_id'.
#   - Postgres (Neon) when POSTGRES_URI is set: survives restarts and is shared by every
#     API container behind a load balancer (needed for deployment).
#   - MemorySaver otherwise: in RAM, lost on restart, separate per container.

# Neon's free plan sleeps after 5 idle minutes and closes every connection. The pool would then try
# its dead connections one by one, waiting longer after each failure, and give up after 15 s, so the
# first question after a pause failed. After 4 idle minutes we test them all at once instead.
MEMORY_IDLE_SECONDS = 240
_memory_pool = None                 # set by create_checkpointer when memory is on Postgres
_last_question = time.monotonic()


def refresh_memory_pool() -> None:
    """Call before each question: after a long pause, drop the connections Neon closed (fresh ones open)."""
    global _last_question
    now = time.monotonic()
    idle, _last_question = now - _last_question, now
    if _memory_pool is None or idle < MEMORY_IDLE_SECONDS:
        return
    try:
        _memory_pool.check()
        logfire.info(f"🔄 Memory DB idle for {idle / 60:.0f} min: dropped closed connections, opening fresh ones.")
    except Exception as e:
        logfire.warning(f"⚠️ Memory DB connection check failed: {e}")


def create_checkpointer():
    global _memory_pool
    if not settings.POSTGRES_URI:
        logfire.warning("⚠️ POSTGRES_URI not set: conversation memory is in RAM and lost on restart.")
        return MemorySaver()
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        # Connection settings required by LangGraph's PostgresSaver. check_connection tests a
        # pooled connection before use: Neon closes idle connections, which would fail otherwise.
        pool = ConnectionPool(
            conninfo=settings.POSTGRES_URI,
            max_size=10,
            timeout=15,
            check=ConnectionPool.check_connection,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )
        saver = PostgresSaver(pool)
        try:
            saver.setup()   # creates the checkpoint tables the first time
        except Exception as e:
            # Two containers starting at once can both try to record the same migration;
            # if the tables already exist that's fine. Anything else is a real error.
            if "checkpoint_migrations_pkey" not in str(e):
                raise
        logfire.info("🗄️ Conversation memory: Postgres (Neon).")
        _memory_pool = pool
        return saver
    except Exception as e:
        logfire.warning(f"⚠️ Postgres unavailable ({e}); falling back to in-memory MemorySaver.")
        return MemorySaver()


checkpointer = create_checkpointer()


# 4. Compile the Graph with Memory
rag_agent = workflow.compile(checkpointer=checkpointer)