"""Rebuild the notebook from the six ordered Python sources and execute it."""
import os
from pathlib import Path
import sys

import nbformat as nb
from nbclient import NotebookClient

os.chdir(Path(__file__).resolve().parent)
doc = nb.v4.new_notebook()
doc.metadata.kernelspec = dict(name="python3",display_name="Python 3",language="python")
doc.cells.append(nb.v4.new_markdown_cell(
    "# Intrusion detection on CIC-IDS2017\nАлдияр and Қайсарбек · CS-2428 · AIKI\n\n"
    "Run in order from A1. See README for the data path and environment. "
    "The last section is a deliberately contaminated control."))
titles = ["Data audit","Cleaning and independent splits","Classical baselines",
          "Weighted neural detector","Locked evaluation","Leakage experiment"]
for j,title in enumerate(titles,1):
    doc.cells.append(nb.v4.new_markdown_cell(f"## Task {j}. {title}"))
    path = Path(f"task{j}/task{j}.py")
    for chunk in path.read_text(encoding="utf8").split("# %%")[1:]:
        doc.cells.append(nb.v4.new_code_cell(chunk.strip()))
print("Executing",len(doc.cells)-7,"code cells with",sys.executable,flush=True)
client = NotebookClient(doc,timeout=3600,kernel_name="python3")
client.execute()
nb.write(doc,"DLC_A1.ipynb")
print("Finished. Run python verify.py to check the saved outputs.")
