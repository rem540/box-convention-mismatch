# -*- coding: utf-8 -*-
"""Build the SPIE (spieman) JEI package for paper 4 (box convention) from manuscript_v2.md.

Outputs in ./submission_JEI/: paper.tex, paper.pdf, cover_letter.tex, cover_letter.pdf,
figures/, spieman.cls + style files, README.
Run:  python make_n8_jei.py
"""
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "submission_JEI"
B_DIR = Path(r"F:/WorkbuddyGZQ/论文/论文B—安静失效—PAA/submission_JEI")

TITLE = "Box convention mismatch: how annotation tightness changes reported mAP in defect detection"
AUTHOR_AFFIL = ("School of Integrated Circuits and Information Engineering, Guangdong Polytechnic Normal "
                "University, No. 155 Huanzhen West Road, Jianggao Town, Baiyun District, Guangzhou 510450, China")
EMAIL = "zhaojianfei@stu.gpnu.edu.cn"

# ---------------------------------------------------------------- inline conversion
def esc(t):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
                 ("$", r"\$")):
        t = t.replace(a, b)
    return t


def inline(text, refs=True, xrefs=False):
    t = text.strip()
    t = t.replace("`", "")
    # protect markdown bold / italic markers
    t = t.replace("**", "\x01").replace("*", "\x02")
    t = esc(t)
    t = t.replace("×", r"$\times$").replace("±", r"$\pm$").replace("→", r"$\to$")
    t = t.replace("≥", r"$\ge$").replace("≤", r"$\le$").replace("−", r"$-$").replace("∈", r"$\in$")
    t = t.replace("§", r"\S ").replace("’", "'").replace("“", "``").replace("”", "''")
    t = t.replace("–", "--").replace("—", "---")
    t = re.sub(r'"([^"]+)"', r"``\1''", t)
    for a, b in (("č", r"\v{c}"), ("ž", r"\v{z}"), ("ö", r'\"{o}'), ("á", r"\'{a}"), ("Č", r"\v{C}")):
        t = t.replace(a, b)
    # bold \x01...\x01
    t = re.sub(r"\x01(.+?)\x01", r"\\textbf{\1}", t)
    # italics \x02...\x02 (avoid \x02 followed by space issues)
    t = re.sub(r"\x02([^\x02]+?)\x02", r"\\emph{\1}", t)
    if refs:
        def cite(m):
            inside = m.group(1)
            ids = []
            for part in inside.split(","):
                part = part.strip()
                mm = re.match(r"^(\d+)\s*[–\-]\s*(\d+)$", part)
                if mm:
                    ids += ["ref%d" % k for k in range(int(mm.group(1)), int(mm.group(2)) + 1)]
                elif part.isdigit():
                    ids.append("ref%d" % int(part))
            return "~\\cite{%s}" % ",".join(ids) if ids else m.group(0)
        t = re.sub(r"\[(\d+(?:\s*[–\-]\s*\d+)?(?:\s*,\s*\d+(?:\s*[–\-]\s*\d+)?)*)\]", cite, t)
    if xrefs:
        t = t.replace("Table 1", r"Table~\ref{tab:kol}").replace("Table 2", r"Table~\ref{tab:neu}")
        t = t.replace("Figure 1", r"Fig.~\ref{fig:matrix}").replace("Figure 2", r"Fig.~\ref{fig:rank}")
        t = t.replace("(§4.4)", r"(Section~\ref{sec:neu})")
    return t


def rows_of(block):
    rows = []
    for ln in block.split("\n"):
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
            continue
        rows.append(cells)
    return rows


def table_env(cap_md, rows_md, label):
    """Split each cell 'mean ± sd / mean ± sd' into two stacked panels: (a) mAP@0.5, (b) mAP@0.5:0.95."""
    rows = rows_of(rows_md)
    n = len(rows[0])
    cap = re.sub(r"^\*\*Table \d+\.\s*", "", cap_md).strip().strip("*").replace("**", "")
    cap = inline(cap)
    head = rows[0]
    body = rows[1:]
    def split_cell(c):
        bold = c.startswith("**") and c.endswith("**")
        inner = c.strip("*").strip()
        parts = [p.strip() for p in inner.split("/")]
        l = parts[0]
        r = parts[1] if len(parts) > 1 else ""
        if bold:
            l, r = "**" + l + "**", "**" + r + "**"
        return l, r

    left, right = [], []
    for row in body:
        l_row, r_row = [], []
        for c in row:
            l, r = split_cell(c)
            l_row.append(l); r_row.append(r)
        left.append(l_row); right.append(r_row)

    def panel(rows_body, subcap):
        lines = [r"\begin{tabular}{@{}l%s@{}}" % ("c" * (n - 1)), r"\toprule",
                 r"\multicolumn{%d}{@{}l}{\textit{%s}} \\[2pt]" % (n, subcap),
                 " & ".join(inline(c) for c in head) + r" \\", r"\midrule"]
        for r in rows_body:
            lines.append(" & ".join(inline(c) for c in r) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(lines)

    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{5pt}",
             r"\caption{%s}\label{%s}" % (cap, label),
             panel(left, "(a) mAP@0.5"), "",
             r"\vspace{4pt}", "",
             panel(right, "(b) mAP@0.5:0.95"),
             r"\end{table}"]
    return "\n".join(lines)


def figure_env(fname, cap_md, label, width=r"\textwidth"):
    cap = re.sub(r"^\*\*Figure \d+\.\*\*\s*", "", cap_md).strip()
    cap = re.sub(r"\s*Source:.*$", "", cap)
    lines = [r"\begin{figure}[htbp]", r"\centering",
             r"\includegraphics[width=%s]{%s}" % (width, fname),
             r"\caption{%s}\label{%s}" % (inline(cap), label), r"\end{figure}"]
    return "\n".join(lines)


def main():
    keep = {}
    if OUT.exists():
        for p in OUT.glob("README*"):
            keep[p.name] = p.read_bytes()
        shutil.rmtree(OUT)
    (OUT / "figures").mkdir(parents=True)
    for k, v in keep.items():
        (OUT / k).write_bytes(v)
    for f in ("Fig1_matrix.pdf", "Fig2_ranking.pdf"):
        shutil.copy2(HERE / "figures" / f, OUT / "figures" / f)
    for sty in ("spieman.cls", "authblk.sty", "cite.sty", "lineno.sty", "setspace.sty", "tocloft.sty"):
        shutil.copy2(B_DIR / sty, OUT / sty)

    md = (HERE / "manuscript_v2.md").read_text(encoding="utf-8")
    md = re.sub(r"^> \*\*Draft.*?\n", "", md, flags=re.S)          # drop draft banner
    md = md.replace("\r\n", "\n")

    m = re.search(r"## Abstract\n\n(.+?)\n\n\*\*Keywords:\*\*\s*(.+?)\n", md, re.S)
    abstract, keywords = m.group(1).strip(), m.group(2).strip()
    md = md[:m.start()] + md[m.end():]

    # references
    refs_block = md.split("## References", 1)[1].strip()
    ref_items = []
    for para in re.split(r"\n\s*\n", refs_block):
        mm = re.match(r"\[(\d+)\]\s*(.+)$", para.strip(), re.S)
        if mm:
            ref_items.append((int(mm.group(1)), " ".join(mm.group(2).split())))
    refs_block_latex = "\n\n".join(r"\bibitem{ref%d} %s" % (n, inline(t, refs=False)) for n, t in ref_items)

    # figures captions from the md Figures section
    figs_sec = md.split("## Figures", 1)[1].split("##", 1)[0]
    fcaps = dict(re.findall(r"\*\*Figure (\d)\.\*\*\s*(.+)", figs_sec))

    body_md = md.split("## 1 Introduction", 1)[1]
    body_md = body_md.split("## Figures", 1)[0] + body_md.split("## References", 1)[0].split("## Figures", 1)[1]
    # body_md now: sections 1..6, Data availability, then references gone? rebuild cleanly instead:
    sec_part = md.split("## 1 Introduction", 1)[1]
    sec_part = sec_part.split("## Figures", 1)[0]
    tail_part = md.split("## References", 1)[0].split("## Figures", 1)[1]
    discl_part = tail_part.split("## Disclosures", 1)[1].split("## Data and code availability", 1)[0].strip()
    data_part = tail_part.split("## Data and code availability", 1)[1].split("## Funding", 1)[0].strip()
    fund_part = tail_part.split("## Funding", 1)[1].strip()
    blocks = [b.strip("\n") for b in re.split(r"\n\s*\n", sec_part) if b.strip()]
    # blocks order: section headings, paragraphs, table captions+table blocks
    out = []
    i = 0
    fig_floats = []
    while i < len(blocks):
        b = blocks[i]
        if b.startswith("## "):
            head = b[3:].strip()
            m1 = re.match(r"^(\d+)\.?\s+(.+)$", head)
            num, name = m1.group(1), m1.group(2)
            labels = {"1": ("sec:intro", None), "2": ("sec:rel", None), "3": ("sec:data", None),
                      "4": ("sec:res", None), "5": ("sec:disc", None), "6": ("sec:concl", None)}
            if num in ("4",):
                # figures are emitted at the end of Results
                pass
            if num == "5":
                out.append("@FIGURES@")
            out.append("\\section{%s}\\label{%s}" % (inline(name), labels[num][0]))
            i += 1
            continue
        if b.startswith("### "):
            head = b[4:].strip()
            m1 = re.match(r"^(\d+)\.(\d+)\s+(.+)$", head)
            name = m1.group(3)
            lab = {"4.1": "sec:matrix", "4.4": "sec:neu"}.get("%s.%s" % (m1.group(1), m1.group(2)))
            if lab:
                out.append("\\subsection{%s}\\label{%s}" % (inline(name), lab))
            else:
                out.append("\\subsection{%s}" % inline(name))
            i += 1
            continue
        if b.strip() in ("---", "***", "___"):
            i += 1
            continue
        if b.startswith("**Table"):
            cap_md = b.split("\n")[0]
            rows_md = blocks[i + 1]
            label = "tab:kol" if cap_md.startswith("**Table 1") else "tab:neu"
            out.append(table_env(cap_md, rows_md, label))
            i += 2
            continue
        if b.startswith("**Figure"):
            i += 1
            continue
        if re.match(r"^\*\*[A-Z][^*]+\.\*\*", b):
            # run-in headed paragraph
            mm = re.match(r"^\*\*([^*]+)\*\*\s*(.*)$", b, re.S)
            head, rest = mm.group(1), mm.group(2)
            out.append(r"\paragraph{%s} %s" % (escape_head(head), inline(rest, xrefs=True)))
            i += 1
            continue
        out.append(inline(b, xrefs=True))
        i += 1
    # insert figure floats at placeholder
    fig1 = figure_env("Fig1_matrix.pdf", "**Figure 1.** " + fcaps.get("1", ""), "fig:matrix")
    fig2 = figure_env("Fig2_ranking.pdf", "**Figure 2.** " + fcaps.get("2", ""), "fig:rank")
    final_blocks = []
    for o in out:
        if o == "@FIGURES@":
            final_blocks += [fig1, fig2]
        else:
            final_blocks.append(o)
    body_tex = "\n\n".join(final_blocks)

    tex = r"""%% Journal of Electronic Imaging submission (SPIE spieman.cls)
%% Generated from manuscript_v2.md by make_n8_jei.py
\documentclass[12pt]{spieman}
\usepackage{amsmath,amsfonts,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{url}
\usepackage{setspace}
\usepackage{tocloft}
\usepackage{lineno}
\linenumbers
\graphicspath{{figures/}}
\setlength{\emergencystretch}{1.5em}

\title{%(title)s}

\author[a]{Jianfei Zhao}

\affil[a]{%(affil)s}

\renewcommand{\cftdotsep}{\cftnodots}
\cftpagenumbersoff{figure}
\cftpagenumbersoff{table}

\begin{document}
\maketitle

\begin{abstract}
%(abstract)s
\end{abstract}

\keywords{%(keywords)s}

{\noindent\footnotesize*Jianfei Zhao, \linkable{%(email)s}}

\begin{spacing}{2}

%(body)s

\section*{Disclosures}

%(disclosures)s

\section*{Data and code availability}

%(data)s

\section*{Funding}

%(funding)s

\begin{thebibliography}{99}

%(refs)s

\end{thebibliography}

\section*{Biography}

{\sloppy
Jianfei Zhao is an undergraduate student at the School of Integrated Circuits and Information Engineering, Guangdong Polytechnic Normal University. His research interests include deep learning and machine vision, with an emphasis on how visual inspection systems behave outside the laboratory: lightweight defect detectors, evaluation protocols for detection benchmarks, and calibration of anomaly detectors under changing imaging conditions. He can be contacted at \mbox{%(email)s}.\par}

\end{spacing}

\end{document}
""" % dict(title=esc(TITLE), affil=esc(AUTHOR_AFFIL), abstract=inline(abstract, refs=False),
           keywords=esc(keywords), email=EMAIL, body=body_tex, data=inline(data_part),
           disclosures=inline(discl_part), funding=inline(fund_part),
           refs=refs_block_latex)
    (OUT / "paper.tex").write_text(tex, encoding="utf-8")

    cover = r"""%% Cover letter — Journal of Electronic Imaging (SPIE)
\documentclass[10pt,a4paper]{letter}
\usepackage[margin=2cm]{geometry}
\usepackage{url}
\signature{Jianfei Zhao}
\address{School of Integrated Circuits and Information Engineering\\
Guangdong Polytechnic Normal University\\
Guangzhou 510450, Guangdong, China\\
\url{zhaojianfei@stu.gpnu.edu.cn}}

\begin{document}

\begin{letter}{The Editor-in-Chief\\Journal of Electronic Imaging\\SPIE and IS\&T}

\opening{Dear Editor,}

I am pleased to submit the manuscript ``Box convention mismatch: how annotation tightness changes reported mAP in defect detection'' for consideration as a research paper in the \emph{Journal of Electronic Imaging}.

Detection papers quote mAP as a property of the detector and the dataset. In defect detection the ground truth is also a convention: some benchmarks release pixel masks whose boxes are the mask extents, others release hand-drawn boxes that are looser. We measure what this convention is worth. On KolektorSDD2 we train YOLOv8n under four box conventions (tight mask box and boxes inflated by $\times$1.10, $\times$1.25 and $\times$1.50; 12 runs) and score every model against all four ground-truth conventions (48 evaluations). With training and evaluation conventions matched, mAP@0.5:0.95 is highest for every convention; a $\times$1.25 mismatch on a tight-trained model costs 9.3 points of mAP@0.5 ($-13\%$) and 48\% of mAP@0.5:0.95, and $\times$1.50 costs 90\%. Scored on matched looser GT, the $\times$1.25-trained model is not worse than the tight one, so the ranking of the two reverses with the evaluation GT. A six-run replication on NEU-DET reproduces the diagonal optimum (6/6 runs), a 37--42\% mAP@0.5:0.95 mismatch penalty and the same ranking reversal. A mild inflation ($\times$1.10) is the most mismatch-tolerant convention; $\times$1.50 destabilises training.

We believe the result matters to the journal's readers for a practical reason: differences of this size are of the same order as the multi-point gains that module papers report, so a mAP comparison without a stated annotation convention cannot be read safely. The analysis is a controlled measurement rather than a new detector, and we make the recommendation explicit: align or report the box convention, and state it in the caption of every table.

The manuscript is original, has not been published before, and is not under consideration elsewhere. Two other manuscripts by the same author on different topics are under review at the journal (anomaly-detector threshold calibration; a 1972 detection-probability model on modern detectors); the three studies share no data, methods or claims. The author has no competing interests to declare. This research received no external funding. The scripts that generate the derived label files, together with the evaluation JSONs, are provided in a public repository.

\closing{Yours sincerely,}

\end{letter}
\end{document}
"""
    (OUT / "cover_letter.tex").write_text(cover, encoding="utf-8")
    (OUT / "abstract_plain.txt").write_text(abstract.replace("**", "").strip() + "\n", encoding="utf-8")
    (OUT / "keywords_plain.txt").write_text(keywords.strip() + "\n", encoding="utf-8")
    print("tex written to", OUT)


def escape_head(h):
    return inline(h.replace("**", ""), refs=False)


if __name__ == "__main__":
    main()
