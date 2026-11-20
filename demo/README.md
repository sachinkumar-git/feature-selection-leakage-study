# Leakage Lab: interactive presentation demo

A self-contained web page that walks through the study and lets you run a live leakage experiment in the browser. It needs no server, no internet and no install, so it is safe to use on a presentation laptop or projector.

## Open it

Double-click `demo/index.html` to open it in Chrome, Edge or Firefox.

Press <kbd>F</kbd> for fullscreen, then use <kbd>→</kbd> / <kbd>←</kbd> (or a presentation clicker) to move between sections.

| Key | Action |
| --- | --- |
| `→` `Space` `PgDn` / `←` `PgUp` | Next / previous section |
| `1`–`8` | Jump to a section |
| `R` | Run the live lab |
| `N` | Step through the p-value corrections (core results slide) |
| `T` | Light / dark theme (light can be easier to read on a washed-out projector) |
| `F` | Fullscreen |
| `?` | Shortcut overlay |

## What each section shows

| # | Section | Suggested talking point | Interaction |
| - | --- | --- | --- |
| 1 | Introduction | 72 samples × 7,128 features: a 100:1 ratio | Animated expression matrix, counters |
| 2 | The trap | The only difference between the two pipelines is which rows the selector sees | Toggle **Safe / Leaky**, then **Trace the data flow** |
| 3 | Live lab | On pure-noise labels the safe score sits at chance (~0.5) while the leaky one reports ~0.9 | Presets, sliders, **Run** (`R`) |
| 4 | Core results | Leaky won all 8 comparisons, yet every Holm-adjusted p = 1.0 | Pick a classifier/selector card; press `N` three times: p = 0.004 → 0.25 → 1.0 |
| 5 | False stability | Leaky selection is perfectly stable *because* it cheats | ANOVA / MI toggle, hover the columns |
| 6 | Consensus | 19–29% fewer features with no detectable loss, but a loss is not ruled out | Classifier / selector / metric heatmap, CI forest plot |
| 7 | When does it matter? | Inflation grows as signal weakens and n shrinks; k has no consistent effect | Switch dataset, hover points |
| 8 | Takeaways | The method is the main contribution | Closing / Q&A |

## Where the numbers come from

Every figure in sections 4–7 is read from the committed result files in `results/` (`core/`, `consensus/`, `novelty/`). `data.js` is generated from those files:

```bash
python demo/build_data.py
```

Re-run it after regenerating any results. It uses only the Python standard library.

The **live lab** (section 3) is a small in-browser re-implementation of the same protocol: stratified 3-fold × 5-repeat CV, an ANOVA F-test top-k selector, k-NN (k = 3) with training-only standardisation, and macro-F1. It runs on synthetic Gaussian data with a 65/35 class split, where 10 features carry signal when *Label signal* > 0. It illustrates the mechanism and does not reproduce the published numbers. Each run uses a new random dataset, so results vary from run to run. That is why the run-history chart is there.

## Files

```text
demo/
├── index.html      # slide structure and copy
├── styles.css      # theme tokens (dark/light), layout, responsive rules
├── data.js         # generated from results/ by build_data.py
├── build_data.py   # CSV → data.js
└── js/
    ├── charts.js   # tiny SVG chart toolkit (scales, axes, tooltip, resize)
    ├── lab.js      # live leakage simulator
    └── app.js      # navigation, pipeline diagram, all result charts
```
