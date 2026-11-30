"""Entry point for running the API server (used in Colab)."""

import os

import uvicorn

from api.app import app


def run(host="0.0.0.0", port=None):
    port = int(port or os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run()