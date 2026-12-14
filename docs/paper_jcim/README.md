# JCIM paper

The section files are the source of the text. `build.py` assembles them into two complete documents for Overleaf.

- `abstract.tex`, `introduction.tex`, `methods.tex`, `results.tex`, `discussion.tex`, `conclusion.tex`: main text
- `si.tex`: Supporting Information, Sections S1 to S6, Tables S1 to S9
- `references.bib`: bibliography of both documents (entries marked CHECK need a name or title from the PDF)
- `build.py`: writes `manuscript.tex` and `supporting_information.tex` (preamble, title, the closing sections,
  bibliography). Do not edit these two by hand; change the section files and run `python docs/paper_jcim/build.py`.
  With `--local DIR` it also writes copies that compile with the TeX Live of the cluster (natbib instead of biblatex).

Overleaf needs `manuscript.tex` and `supporting_information.tex` (each has the bibliography embedded) and the figures `Reactions.png`,
`v6_t1x_forces.pdf`, `v6_forces.pdf`, `v6_barriers.pdf` (the last three are in `figures/paper/`).

Numbers: `python pipeline/check_paper_jcim.py` checks the main text and SI Tables S5 to S9 against `results/`
(0 Beanstandungen). The three checks cited from the Discussion come from `pipeline/discussion_checks.py`.
Each block of text names its results file in a comment. Open points are marked `% TODO`.
