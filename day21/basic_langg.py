
from typing import TypedDict
from langgraph.graph import StateGraph, END


# ============================================================
# 1. STATE
# ============================================================

class State(TypedDict):
    number: int


# ============================================================
# 2. NODE 1 - DOUBLE
# ============================================================

def double(state: State):
    new_number = state["number"] * 2

    print("Doubling:", state["number"], "->", new_number)

    return {"number": new_number}


# ============================================================
# 3. NODE 2 - FINISH
# ============================================================

def finish(state: State):
    print("\nFinal number:", state["number"])

    return {}


# ============================================================
# 4. DECISION FUNCTION
# ============================================================

def decision(state: State):

    if state["number"] < 100:
        return "double"

    return "finish"


# ============================================================
# 5. BUILD LANGGRAPH
# ============================================================

graph = StateGraph(State)

# Register nodes
graph.add_node("double", double)
graph.add_node("finish", finish)

# Set starting node
graph.set_entry_point("double")

# Add conditional edges
graph.add_conditional_edges(
    "double",
    decision,
    {
        "double": "double",
        "finish": "finish"
    }
)

# Connect finish to END
graph.add_edge("finish", END)


# ============================================================
# 6. COMPILE GRAPH
# ============================================================

app = graph.compile()


# ============================================================
# 7. EXECUTE GRAPH
# ============================================================

result = app.invoke({"number": 5})

print("\nFinal State:", result)
