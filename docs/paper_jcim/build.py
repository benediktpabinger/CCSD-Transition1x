"""Assemble the JCIM manuscript and its Supporting Information from the section files.

    python docs/paper_jcim/build.py            writes manuscript.tex and supporting_information.tex next to this file
    python docs/paper_jcim/build.py --local D  also writes test copies into directory D that compile with the old
                                               TeX Live of the cluster (natbib + BibTeX instead of biblatex)

The two output files are complete documents for Overleaf (pdfLaTeX, bibliography with Biber). The bibliography (references.bib) is embedded in each. They need
the figures Reactions.png, v6_t1x_forces.pdf, v6_forces.pdf, v6_barriers.pdf, toc_v8.pdf in the same folder.
The section files (abstract, introduction, methods, results, discussion, conclusion, si) stay the source of the text;
do not edit the two output files by hand.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

TITLE = r'Errors of Machine-Learned Interatomic Potentials Trained on OMol25 Grow with Multireference Character at Transition States'
AUTHORS = r'''% TODO to confirm with the co-authors: order, the form of each name, corresponding author
\author[1]{Benedikt Pabinger}
\author[2,3]{Andreas Burger}
\author[1]{Emma Christine Lei Hovmand}
\author[1]{Arghya Bhowmik*}
\affil[1]{Department of Energy Conversion and Storage, Technical University of Denmark, 2800 Kongens Lyngby, Denmark}
\affil[2]{University of Toronto, Toronto, Ontario, Canada}
\affil[3]{Vector Institute, Toronto, Ontario, Canada}'''
EMAIL = r'*Email: arbh@dtu.dk'

PRE = r'''\documentclass[letterpaper,12pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{geometry}
\geometry{margin = 1in}
\usepackage{setspace}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage[font = small, labelfont = bf, labelsep = period]{caption}
\usepackage[section]{placeins}  % floats stay in their section; \FloatBarrier keeps them in their subsection
\usepackage{float}
%%BIB%%
\usepackage[hidelinks]{hyperref}
%%AUTH%%
\setcounter{secnumdepth}{2}     % numbered sections, so that section references print a number
\setlength{\parskip}{0pt}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.8}
'''
BIB_OVERLEAF = r'''\usepackage[style = chem-acs, articletitle = true, doi = true]{biblatex}
\addbibresource{references.bib}
\let\cite\supercite             % superscript numbers, as in the journal'''
BIB_LOCAL = r'''\usepackage[super,sort&compress,numbers]{natbib}'''
AUTH_OVERLEAF = r'\usepackage{authblk}'

TAIL = r'''
\section*{Data and Software Availability}
% TODO confirm with the authors: is the repository public, and is a frozen copy (e.g. Zenodo) planned?
Transition1x\cite{schreiner2022transition1x} and OMol25\cite{omol25} are publicly available, as are the four models (eSEN and UMA through fairchem, MACE-OMol through the MACE repository). The reference calculations were run with ORCA 6.0.1, the $N_\mathrm{FOD}$ calculations with PySCF 2.12.1, and the transition-state searches with ML-FSM 1.0.1 and Sella 2.6.0, which are available from their developers. The scripts of this work and the tables of results from which every number, figure and table of this article is produced are available at \url{https://github.com/benediktpabinger/CCSD-Transition1x}.

\section*{Supporting Information}
The Supporting Information is available free of charge. It contains the DFT protocol and its agreement with the OMol25 labels (Section~S1), the selection of the reactions (Section~S2), the settings of the transition-state search (Section~S3), the outcome of the searches (Section~S4), details of the error measures and of the spin-class comparison (Section~S5), and the checks on possible causes of the errors, including the settings of the control model (Section~S6).

\section*{Acknowledgements}
% TODO funding, computing resources (Niflheim), people to thank. ACS also asks that the use of AI tools is stated here.
TODO

\section*{Notes}
The authors declare no competing financial interest.
'''

TOC = r'''
\newpage
\section*{For Table of Contents Only}
% figures/paper/toc_v8.pdf (pipeline/plot_toc_v8.py), 3.25 in x 1.75 in, a schematic
\begin{center}
\includegraphics[width=3.25in]{toc_v8.pdf}
\end{center}
'''


def body(name):
    """Section file without full-line comments."""
    lines = open(os.path.join(HERE, name), newline='').read().split('\n')
    text = '\n'.join(l for l in lines if not l.lstrip().startswith('%'))
    return re.sub(r'\n{3,}', '\n\n', text).strip() + '\n'


def manuscript(local):
    pre = PRE.replace('%%BIB%%', BIB_LOCAL if local else BIB_OVERLEAF).replace('%%AUTH%%', '' if local else AUTH_OVERLEAF)
    if local:
        head = '\\title{%s}\n\\author{Benedikt Pabinger, Andreas Burger, Emma Christine Lei Hovmand and Arghya Bhowmik}\n\\date{%s}\n' % (TITLE, EMAIL)
        refs = '\\bibliographystyle{unsrtnat}\n\\bibliography{references}\n'
    else:
        head = '%s\n\\title{%s}\n\\date{%s}\n' % (AUTHORS, TITLE, EMAIL)
        refs = '\\printbibliography\n'
    methods = '\\section{Computational Methods}\n\\label{sec:methods}\n' + body('methods.tex')
    results = '\\section{Results}\n\\label{sec:results}\n' + body('results.tex') + '\\FloatBarrier\n'
    parts = [pre, head, '\\begin{document}\n\\maketitle\n\\onehalfspacing  % \\doublespacing if the journal asks for it\n',
             body('abstract.tex'), body('introduction.tex'), methods, results, body('discussion.tex'),
             body('conclusion.tex'), TAIL, refs, TOC, '\\end{document}\n']
    return '\n'.join(parts)


def si(local):
    pre = PRE.replace('%%BIB%%', BIB_LOCAL if local else BIB_OVERLEAF).replace('%%AUTH%%', '' if local else AUTH_OVERLEAF)
    pre += r'''\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thepage}{S\arabic{page}}
'''
    title = 'Supporting Information\\\\[1ex] \\large ' + TITLE
    if local:
        head = '\\title{%s}\n\\author{Benedikt Pabinger, Andreas Burger, Emma Christine Lei Hovmand and Arghya Bhowmik}\n\\date{}\n' % title
        refs = '\\bibliographystyle{unsrtnat}\n\\bibliography{references}\n'
    else:
        head = '%s\n\\title{%s}\n\\date{}\n' % (AUTHORS, title)
        refs = '\\printbibliography\n'
    parts = [pre, head, '\\begin{document}\n\\maketitle\n\\tableofcontents\n\\newpage\n', body('si.tex'),
             '\\FloatBarrier\n', refs, '\\end{document}\n']
    return '\n'.join(parts)


def check(text, name):
    """Every \\ref has a \\label and every \\cite key is in references.bib."""
    labels = set(re.findall(r'\\label\{([^}]*)\}', text))
    keys = set(re.findall(r'@\w+\{([^,]*),', open(os.path.join(HERE, 'references.bib')).read()))
    bad = [r for r in re.findall(r'\\ref\{([^}]*)\}', text) if r not in labels]
    bad += [k for c in re.findall(r'\\cite\{([^}]*)\}', text) for k in c.split(',') if k.strip() not in keys]
    if bad:
        sys.exit('%s: undefined %s' % (name, sorted(set(bad))))


BIBFILE = ('\n% The bibliography is embedded here, after the text, so that this file is all Overleaf needs besides the\n'
           '% figures. LaTeX writes references.bib from this block on every run.\n'
           '\\begin{filecontents}[overwrite]{references.bib}\n' + open(os.path.join(HERE, 'references.bib')).read()
           + '\\end{filecontents}\n\n\\end{document}\n')


def embed(text):
    """Put the bibliography block at the end of the file, just before \\end{document}."""
    assert text.rstrip().endswith('\\end{document}')
    return text.rstrip()[:-len('\\end{document}')] + BIBFILE

for name, fn in (('manuscript.tex', manuscript), ('supporting_information.tex', si)):
    text = fn(False)
    check(text, name)
    text = embed(text)
    open(os.path.join(HERE, name), 'w', newline='').write(text)
    if '--local' in sys.argv:
        out = sys.argv[sys.argv.index('--local') + 1]
        open(os.path.join(out, name), 'w', newline='').write(embed(fn(True)))
print('written manuscript.tex, supporting_information.tex')
