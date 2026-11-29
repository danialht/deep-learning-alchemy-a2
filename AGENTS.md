# Project conventions

## Plotting style

Use these defaults for experiment figures unless the user requests an override.
Keep figures professional, minimal, legible, and suitable for an academic text.

- Figures are intended to serve as the complete answers beneath the assignment's
  problem statements, without accompanying prose. Make each figure self-contained:
  use concise, informative captions and annotations to identify settings, metrics,
  relevant fits or predictions, and the main conclusion needed to answer the problem.
  Include essential context and qualifications, but avoid redundant explanations,
  implementation details, and lengthy commentary. Aim for the clarity and brevity
  of an academic figure; include only information that helps interpret the result
  or answers the question. Explanatory captions are appropriate for this purpose.

- Style consistency is a priority, both across figures and within a multipanel
  figure. Keep fonts, colors, markers, spacing, and legend formatting consistent.
  Do not mix inside-panel and outside-panel legend placement in the same figure.
  By default, put legends outside the plotting area, with one shared, horizontal,
  frameless legend per row when that row's panels share the same encoding. Use
  the same font size, alignment, and distance from the panels for every row;
  reserve layout space so legends never overlap titles, labels, or data.
- Use a white background, STIXGeneral serif text, matching STIX math, and
  dark-gray (`#333333`) labels. In Matplotlib set `font.family='serif'`,
  `font.serif=['STIXGeneral']`, and `mathtext.fontset='stix'`. Use LaTeX-style
  math expressions inside `$...$` for symbols, subscripts, and equations so text
  and math remain visually consistent. The default MathText renderer needs no
  external LaTeX installation; enable `text.usetex` only when full LaTeX is
  required and its toolchain and matching fonts have been verified.
- For categorical comparisons, use this fixed palette: blue `#0072B2`,
  vermillion `#D55E00`, teal `#009E73`, purple `#CC79A7`, orange `#E69F00`.
  Use charcoal `#333333` for baselines or theoretical references. Assign colors
  by scientific meaning, not plotting order; preserve method colors across figures.
- For ordered quantities such as token budget or width, use consistently ordered
  samples from `viridis`. Use marker shapes or line styles as redundant identifiers.
- Plot measured results with filled markers, fitted curves with solid lines,
  extrapolations with dashed lines, and predicted target values with open markers.
  Do not imply a fit by connecting sparse points without explaining the connection.
- Show uncertainty with light bands; specify whether it is standard deviation,
  a confidence interval, or fit uncertainty. Never invent uncertainty from one run.
- Report fits beneath each panel, outside its axes, with one compact block per
  series in the same color as its plotted points. Include the equation, coefficients
  (slope for a linear fit), and R-squared for linear regressions; identify the series and define any
  normalization or transformed variable. Omit R-squared from quadratic reports:
  our three-point quadratic fits interpolate exactly, making it uninformative.
  For quadratics, report all coefficients
  and define the varying slope as dL/dx = 2ax + b. Keep placement, spacing, and
  precision consistent across panels. By default, report results without drawing
  fitted curves unless requested.
- Fit in the displayed coordinates: for a logarithmic axis, transform that
  variable before fitting (natural log by default, explicitly stated). Preserve
  the requested polynomial degree: a quadratic on a log-x panel is quadratic in
  log(x), while a linear fit is linear in log(x). State reference scales used
  inside logarithms and the coordinate in which a slope is measured. Report the
  number of points in saved fit data; do not add explanatory figure footers unless
  requested.
- For noisy time series, any smoothing must be disclosed; retain a faint raw trace
  alongside a prominent smoothed trace. Do not smooth by default.
- Use `cividis` as the default sequential loss heatmap, with `viridis` as an
  alternative; use `Blues` for confusion matrices. Use `RdBu_r` centered at zero
  for signed differences. Avoid rainbow/jet. Share color limits across comparable
  heatmaps; normalized confusion matrices ordinarily use a 0–1 scale.
- Size figures for their final manuscript placement: about 3.4 inches for one
  column and 7 inches for a full-width figure. Start with 10 pt axis labels,
  8–9 pt ticks/legends, 10 pt bold panel labels, 1.5 pt curves, and 4–5 pt markers.
- Remove top/right spines on ordinary scatter/line plots. Keep major grids faint;
  avoid dense minor grids. Use frameless legends, concise labels with units, and
  captions for long explanations. Do not obscure data with legends.
- Explicitly include "log scale" in the label of every logarithmic axis (x or y),
  alongside the variable and units. Do not rely on tick spacing to convey this.
- Choose linear/log axes deliberately based on the scientific question; honor
  explicit user choices. Do not force loss axes to start at zero. Keep comparable
  panels on shared scales when that supports the intended comparison.
- Export PDF with embedded fonts for manuscripts and PNG at 300 dpi for previews.
  Size figures before export so text stays readable when inserted in a document.
- Record data provenance and the metric reduction (e.g. final vs minimum logged
  loss). Distinguish W&B logging steps from optimizer updates. Retain raw fetched
  histories so derived plots can be reproduced without another download.

For P1(b), record the requested predictions before inspecting held-out results.
Do not launch training merely to obtain measurements already supplied by the course.
