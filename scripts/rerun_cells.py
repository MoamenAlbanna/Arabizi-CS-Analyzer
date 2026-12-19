"""Re-execute only selected cells of a notebook (e.g. to refresh a figure without retraining).
    python -m scripts.rerun_cells notebooks/02_model1_scratch_transformer.ipynb 1 18
"""
import os
import sys

import nbformat
from nbclient import NotebookClient

path, idx = sys.argv[1], [int(i) for i in sys.argv[2:]]
nb = nbformat.read(path, 4)
client = NotebookClient(nb, timeout=-1, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(os.path.abspath(path))}})
with client.setup_kernel():
    for i in idx:
        client.execute_cell(nb.cells[i], i)
nbformat.write(nb, path)
print("re-executed cells", idx)
