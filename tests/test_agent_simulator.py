from typekv.agent_simulator import run_demo, validate_tool_arguments


def test_demo_retrieves_early_identifiers() -> None:
    results = run_demo()
    exact = results["TypeKV Exact"]
    assert exact.retrieved["customer_id"] == "C1024"
    assert exact.retrieved["transaction_id"] == "T9087"
    assert exact.tool_arguments_valid
    assert validate_tool_arguments({
        "customer_id": "C1024",
        "transaction_id": "T9087",
    })
