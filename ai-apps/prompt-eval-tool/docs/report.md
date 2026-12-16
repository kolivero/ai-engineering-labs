# Report

An HTML page with accuracy-over-time charts built from the saved runs. Back to the [README](../README.md).

```bash
python -m prompt_eval_tool                 # 1. run the evaluation (saves a file in runs/)
python -m prompt_eval_tool.report --open   # 2. write report.html from every run in runs/ and open it
```

The report needs at least one file in `runs/`, so run the evaluation first. It covers every run; the newest one is the "current" run in the headline numbers and the "Latest run" table. To see a trend, edit a prompt in `prompts.toml` and run the evaluation again before rebuilding the report.

The page is a single self-contained file (no server, no internet needed), so you can open it, attach it, or commit it. It shows:

- **Headline numbers:** the best prompt in the latest run, how its accuracy moved since the previous run, the number of runs, and how many cases fail under every prompt.
- **Accuracy over time:** one line per prompt, one point per run. A ◆ marks a run where that prompt's text was edited, so you can see what an edit did to the line. Hover (or use the arrow keys) to see every prompt's value, the commit, and a warning when the test cases changed between runs.
- **Accuracy over time by difficulty:** the same lines split into easy, medium and hard panels (difficulty comes from the test cases CSV).
- **Latest run, cases failing under every prompt, and a table view of every run** with all the values behind the charts.

If you have runs from more than one model, a model picker appears at the top and each model gets its own charts. Colors follow the prompt name, so a prompt keeps its color when new prompts are added. At most 8 prompts are plotted; the rest are in the tables. Dark mode follows your system setting. When two prompts have the same accuracy their lines overlap, so use the tooltip or the table to tell them apart.

Options: `--runs-dir`, `--test-cases` (for difficulty), `--output` (default `report.html`), and `--open`. Run files that cannot be read are skipped with a warning. With a single run there is nothing to trend yet, so the charts show one point per prompt.
