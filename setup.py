#!/usr/bin/env python
"""
setup.py – One-command setup for the ColPali RAG system
DSAI 413 – Assignment 1

Run:  python setup.py
This will:
  1. Install all dependencies
  2. Download the 10 arXiv papers
  3. Build the ColPali index
  4. Launch the Streamlit app
"""
import subprocess
import sys

def run(cmd):
    print(f"\n>>> {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"Command failed: {cmd}")
        sys.exit(1)

print("=" * 60)
print("ColPali Multi-Modal RAG – DSAI 413 Setup")
print("=" * 60)

# 1. Dependencies
run(f"{sys.executable} -m pip install -r requirements.txt")

# 2. Download dataset
run(f"{sys.executable} download_dataset.py")

# 3. Build index
run(f"{sys.executable} cli.py index")

# 4. Launch app
print("\n✓ Setup complete! Launching Streamlit app…")
run("streamlit run app.py")
