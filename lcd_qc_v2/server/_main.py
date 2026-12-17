"""Entry point for lcd_qc_v2 FastAPI server. Default port: 8084."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))


def main() -> None:
    p = argparse.ArgumentParser(description="IP4R LCD QC v2 Inference Server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8084)
    p.add_argument("--reload", action="store_true")
    args = p.parse_args()
    uvicorn.run("server.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
