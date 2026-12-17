"""DELPHINUS launcher — one command: API + React UI.

    python run.py            # serve on http://localhost:8000
    python run.py --open     # serve + open browser
    python run.py --host 0.0.0.0 --port 8001
"""
from __future__ import annotations
import argparse, os, sys, webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
VERSION = "2.0.0"


def main():
    ap = argparse.ArgumentParser(description=f"DELPHINUS v{VERSION} acoustic lab")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (127.0.0.1 = this machine only; 0.0.0.0 = allow LAN)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true", help="open browser at http://HOST:PORT")
    args = ap.parse_args()

    dist = os.path.join(ROOT, "web", "dist")
    if not os.path.isdir(dist):
        print(f"DELPHINUS v{VERSION}")
        print("React bundle (web/dist) not found — the API will serve JSON only.")
        print("Build the UI:  cd web && npm install && npm run build")
    display_host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    url = f"http://{display_host}:{args.port}"
    print(f"DELPHINUS v{VERSION} — {url}")
    print("Press Ctrl+C to stop.")
    if args.open:
        webbrowser.open(url)
    import uvicorn
    try:
        uvicorn.run("api.main:app", host=args.host, port=args.port)
    except KeyboardInterrupt:
        print("\nDELPHINUS stopped — goodbye.")


if __name__ == "__main__":
    main()
