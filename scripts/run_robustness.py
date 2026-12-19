"""Research bonus 5.3: robustness to synthetic code-switching.  Run from the project root:
    python -m scripts.run_robustness        (resumable; ~12 min on 2 CPU cores)
    python scripts/make_robustness_fig.py   (the figure)"""
from src.robustness import diagnose, run

if __name__ == "__main__":
    run()
    diagnose()
