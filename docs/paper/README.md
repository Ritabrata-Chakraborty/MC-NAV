# MC-NAV manuscript

Anonymous development-results manuscript formatted for IEEE Transactions on Artificial Intelligence. The snapshot covers 10 completed seed-0 configurations and the available records for three in-progress configurations. The acquisition time and checkpoint counts are printed in the manuscript.

## Build the PDF

From the directory containing the extracted source files, run:

    latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript.tex

The source bundle includes the IEEEtran manuscript, bibliography, generated tables, and figures. Building it requires TeX with IEEEtran, BibTeX, and latexmk.

## Data and figures

The supplementary development_flights.csv preserves the recorded measurements and categorical outcome for each method, checkpoint, and development route. The route index retains its original order within the 160-route evaluation. Each target density contains two maps with eight route draws per map. Later checkpoints reuse those routes. Only development records go into this supplement.

The included LaTeX tables and figures correspond to the stated snapshot. In the MC-NAV workspace, regenerate them from the current synced results by running the following command from the repository root, substituting the acquisition time of those results:

    python3 -m src.draw.paper --snapshot '25 December 2026, 23:14 EST'

The generator reads the development evaluation JSON files, training JSONL logs, and existing Isaac Sim map previews. The title, abstract, conclusions, and manually described experimental contrasts should be reviewed against the updated runs before circulating a refreshed version.

[IEEE Transactions on Artificial Intelligence author instructions](https://cis.ieee.org/publications/ieee-transactions-on-artificial-intelligence/information-for-authors-tai)

## Manuscript revision

The revision adapts PaperOrchestra's outline, literature synthesis, reviewer reflection, and side-by-side comparison stages. Two read-only Codex CLI sessions reviewed the initial draft against the implementation, development logs, and local papers. A final Codex CLI session checked the revision against that evidence. The plotting and LaTeX build ran locally. [PaperOrchestra source at the reviewed revision](https://github.com/google-research/paper-orchestra/tree/93a0d18f4d099aacf786c329e274f2c50777243f)
