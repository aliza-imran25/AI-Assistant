from langgraph.checkpoint.memory import MemorySaver

def get_memory():
    # create_react_agent in LangGraph uses a checkpointer for state
    return MemorySaver()