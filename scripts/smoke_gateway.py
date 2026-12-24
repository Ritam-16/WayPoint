from fastapi.testclient import TestClient

from waypoint.gateway.app import app

with TestClient(app) as client:

    # 1. Health check
    response = client.get("/health")
    print("\nHEALTH:")
    print(response.json())

    # 2. Discover tools
    response = client.post(
        "/find_tools",
        json={
            "task": "add two numbers",
            "top_k": 3
        }
    )
    print("\nFIND TOOLS:")
    print(response.json())

    # 3. Execute calculator
    response = client.post(
        "/call_tool",
        json={
            "tool_id": "calc.add",
            "args": {
                "a": 2,
                "b": 3
            }
        }
    )
    print("\nCALL TOOL:")
    print(response.json())