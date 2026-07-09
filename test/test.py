from langchain.tools import tool

@tool
def add(a: int, b: int) -> int:
    """Adds `a` and `b`.

    Args:
        a: First int
        b: Second int
    """
    return a + b

answer = add.invoke({"a": 5, "b": 3})
print(f"The answer is: {answer}")
