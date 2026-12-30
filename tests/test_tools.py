
from tools import calculator, search_documents


def test_calculator_addition():
    result = calculator.invoke({
        "a": 10,
        "b": 5,
        "operation": "add"
    })
    assert result == "Result: 15.0"


def test_calculator_multiplication():
    result = calculator.invoke({
        "a": 25,
        "b": 4,
        "operation": "multiply"
    })
    assert result == "Result: 100.0"


def test_calculator_division_by_zero():
    result = calculator.invoke({
        "a": 10,
        "b": 0,
        "operation": "divide"
    })
    assert result == "Error: Division by zero is not allowed."


def test_calculator_invalid_operation():
    result = calculator.invoke({
        "a": 10,
        "b": 5,
        "operation": "power"
    })
    assert result == (
        "Invalid operation. Use add, subtract, multiply, or divide."
    )


def test_document_search():
    result = search_documents.invoke({
        "query": "Which database is used in this project?"
    })
    assert "ChromaDB" in result
