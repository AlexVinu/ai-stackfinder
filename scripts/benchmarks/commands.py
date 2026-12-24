"""Measure cold CLI parsing for the same snapshot preview arguments. Requires Typer."""

import statistics
import subprocess
import sys
import time

CASES = {
    "argparse": """
from argparse import ArgumentParser
p=ArgumentParser()
cmd=p.add_subparsers().add_parser('snapshot')
cmd.add_argument('source')
cmd.add_argument('file')
cmd.add_argument('--review',action='store_true')
args=p.parse_args()
assert args.review and args.source=='dev'
""",
    "typer": """
import typer
app=typer.Typer()
@app.callback()
def root(): pass
@app.command()
def snapshot(source:str,file:str,review:bool=False):
    assert review and source=='dev'
app()
""",
}


if __name__ == "__main__":
    for name, program in CASES.items():
        times = []
        for _ in range(7):
            start = time.perf_counter()
            subprocess.run(
                [sys.executable, "-I", "-c", program, "snapshot", "dev", "tools.jsonl", "--review"],
                check=True,
            )
            times.append((time.perf_counter() - start) * 1000)
        print(name, round(statistics.median(times), 2), "ms")
