"""Convenience launcher so `python main.py` starts `app.main` cleanly from the root."""

from app.main import run_server

if __name__ == "__main__":
    run_server()
