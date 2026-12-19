"""Tiny helper to build notebooks from a list of cells ("## markdown" strings start with 'MD:')."""
import nbformat as nbf


def build(cells, path):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for c in cells:
        c = c.strip("\n")
        if c.startswith("MD:"):
            nb.cells.append(nbf.v4.new_markdown_cell(c[3:].strip("\n")))
        else:
            nb.cells.append(nbf.v4.new_code_cell(c))
    nbf.write(nb, path)
