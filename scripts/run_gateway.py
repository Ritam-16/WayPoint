"""Run the Waypoint gateway via uvicorn.

Usage:
    python scripts/run_gateway.py
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "waypoint.gateway.app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )