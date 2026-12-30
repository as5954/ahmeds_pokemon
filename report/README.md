# Coursework report

Built on the official template. `rl_project.sty` is the provided file, unmodified, and
`rl_project_template.tex` is the provided main file with the title, authors and sections
filled in. Extra packages are loaded in `commands.tex` (amsmath, xcolor).

## Compile

- **Overleaf:** New Project > Upload Project > this zip. Set the main document to
  `rl_project_template.tex` and compile.
- **Locally:** `latexmk -pdf rl_project_template.tex`

Keep all the files together: `commands.tex` and `generated/` supply the agent names and
numbers, `figures/` the figures and `references.bib` the citations.

## Before submitting

1. Resolve every piece of red text (search for `\todo`): usernames, GenAI declaration,
   optional member sentences.
2. Check that Section 7 still ends on or before page 7.

## Rebuild the numbers and figures

Put this folder at `report/` in the repo and run `python report/make_report_assets.py`
(needs numpy, scipy, matplotlib). It uses every finished seed. The move-order analysis uses
seeds 42-44 now, and all five once `bash experiments/launch_report_runs.sh move_order` has
been run for seeds 45-46.

A few numbers are typed in the text, so check them if the runs change: 75-87k battles,
KL 0.02-0.03, the 1.5M-decision averages (59% / 61%), "29-32%", "2-4 points" and
"5-8 times sooner".
