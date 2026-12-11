# Editing the thesis

Open [main.tex](main.tex) as the root document in your LaTeX editor. Edit the chapter files in [chapters/](chapters/). The [reading PDF](../thesis-draft.pdf) and [citation guide](../citation-guide.md) are in the parent folder.

| File or folder | Contents |
| --- | --- |
| [main.tex](main.tex) | Cover, chapter order and appendices |
| [preamble.tex](preamble.tex) | Page layout, headers and bibliography settings |
| [chapters/](chapters/) | Abstract and chapter text |
| [figures/](figures/) and [images/](images/) | Diagram source, figure layouts and illustrations |
| [tables/](tables/) | Experiment conditions and full results |
| [references.bib](references.bib) | Bibliography |
| [provenance.tex](provenance.tex) | Sources and run identifiers |

## Building the PDF

From this directory, run `latexmk -pdf main.tex` or `tectonic main.tex`. The project uses BibTeX. With pdfLaTeX alone, run pdfLaTeX, BibTeX on `main`, then pdfLaTeX twice.

Both commands update `main.pdf` here. Open [thesis-draft.pdf](../thesis-draft.pdf) from the parent folder. It links directly to the compiled PDF, so each successful build is available there automatically.

The layout adapts the [TU Berlin dbta thesis template](https://git.tu-berlin.de/dbta/templates/Thesis_template). Its license is included in [TEMPLATE-LICENSE.txt](TEMPLATE-LICENSE.txt).
