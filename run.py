"""DELPHINUS launcher — one command: API + React UI on http://localhost:8000

    python run.py            # serve
    python run.py --open     # serve + open browser
    python run.py --port 8001
"""
from __future__ import annotations
import argparse, os, sys, webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(description="DELPHINUS acoustic lab")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open browser at http://localhost:PORT")
    args = ap.parse_args()

    dist = os.path.join(ROOT, "web", "dist")
    if not os.path.isdir(dist):
        print("React bundle (web/dist) not found — the API will serve JSON only.")
        print("Build the UI:  cd web && npm install && npm run build")
    if args.open:
        webbrowser.open(f"http://localhost:{args.port}")
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
