"""python -m hte.api [--port 8765] [--reload]"""
import argparse

import uvicorn

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--reload", action="store_true")
args = ap.parse_args()
uvicorn.run("hte.api.app:app", host="127.0.0.1", port=args.port, reload=args.reload)
