# Coursework report

| Path | What it is |
|---|---|
| `main.tex` | Report entry point: preamble, abstract, `\input` of each section |
| `sections/1_problem.tex` … `7_personal.tex` | The seven counted sections, in the order the spec requires |
| `sections/8_genai.tex` | Generative AI declaration (not counted). **Must be edited by the group.** |
| `sections/appendix.tex` | Appendices A–D (not counted) |
| `references.bib` | Bibliography (natbib / `plainnat`) |
| `generated/` | `numbers.tex` (every number quoted in the text), `tab_*.tex`, `stats.json`. Written by the script below; do not edit by hand. |
| `figures/` | All figures as PDF (used by LaTeX) and PNG (for slides and video) |
| `make_report_assets.py` | Rebuilds `generated/` and `figures/` from the run folders |
| `video_plan.md` | Plans and scripts for both videos |

## Build

1. **Use the provided template.** Copy its style file into this folder.
   Replace the two lines marked `TEMPLATE` in `main.tex` with the template's
   own `\usepackage{...}` line and title/author format, and remove any
   packages the template forbids. The spec says not to modify the template;
   everything after `\begin{document}` is independent of it. The source was
   written against the NeurIPS 2024 style, which the course template is based
   on.
2. Fill in the group number and member names in `main.tex`.
3. `latexmk -pdf main.tex`, or `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
4. **Check the page count.** Sections 1–7, including figures and tables,
   must fit in **7 pages**; the GenAI declaration, references and appendices
   come after and don't count. The source has about 3,400 words of body text
   plus 5 floats, which we estimate at 6.5–7 pages. It has not been compiled
   yet, because no LaTeX installation was available. If it runs over:
   - Shrink the architecture figure to `width=0.85\linewidth`.
   - Move `tab:behaviour` to the appendix and keep its three bullet points.
   - Shorten Section 2.
5. Read the whole PDF once and check every claim against
   `generated/stats.json`. Each group member must be able to explain all of it.

## Before submitting

- [ ] Template substituted, names filled in, compiles, at most 7 pages.
- [ ] **GenAI declaration** (`sections/8_genai.tex`) is accurate and complete,
      including who wrote which code and how each member used AI tools.
- [ ] Every reference checked against its source (`references.bib`).
- [ ] Personal experience: add members' own sentences if wanted.
- [ ] Presentation video at most 4 minutes, every member speaks
      (`video_plan.md`).
- [ ] Agent video at most 2 minutes, before and after (`video_plan.md`).
- [ ] Source code `.zip` includes the README with reproduction steps and
      third-party acknowledgements. Leave out `node_modules`, `.venv` and
      intermediate checkpoints.
- [ ] Group contribution form.
