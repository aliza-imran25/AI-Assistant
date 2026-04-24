from langchain.tools import tool
from rag import get_context
import re

@tool
def calculator(expression: str) -> str:
    """Useful for basic math. Input should be a math expression like '2+2'."""
    # Basic safety check: allow only numbers and operators
    if not re.match(r"^[0-9\+\-\*\/\(\)\. ]+$", expression):
        return "Error: Invalid characters in math expression."
    try:
        return str(eval(expression, {"__builtins__": None}, {}))
    except Exception as e:
        return f"Math Error: {e}"

@tool
def search(query: str) -> str:
    """Searches the web for information."""
    return f"Search results for: {query} (Integration placeholder)"

@tool 
def resume_rag(query: str) -> str:
    """Retrieves relevant context from the uploaded documents or Job Descriptions."""
    context = get_context(query)
    return f"Relevant Resume/JD Context: \n {context}"