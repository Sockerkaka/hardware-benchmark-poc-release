"""Self-contained HTML export built only from the authoritative RF summary service."""

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path

from ..reports.rf_summary import summarize
from ..reports.rf_validation import items, number, obj
from .rf_assets import CSS, SCRIPT

MAX_HTML_BYTES = 16 * 1024 * 1024


def escaped(value: object) -> str:
    return html.escape(str(value), quote=True)


def serialized(value: object) -> str:
    """Escape JSON for inert script text, including adversarial closing-script strings."""
    return (
        json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def display(value: object, *, scale: float = 1, suffix: str = "") -> str:
    if value is None:
        return "Not available"
    return f"{number(value, 'display') * scale:,.3f}{suffix}"


def render_html(summary: dict[str, object]) -> str:
    """Internal renderer; callers use export_html to validate original saved evidence."""
    context = obj(summary["context"])
    cases = [obj(value) for value in items(summary["cases"])]
    valid = sum(case["status"] == "ok" for case in cases)
    groups = sorted({int(str(case["group"])) for case in cases if case["group"] is not None})
    options = "".join(f'<option value="{group}">Group {group}</option>' for group in groups)
    if not options:
        options = '<option value="">No valid group</option>'
    controls: list[str] = []
    table: list[str] = []
    details: list[str] = []
    for index, case in enumerate(cases):
        case_id = escaped(case["case_id"])
        enabled = case["status"] == "ok"
        controls.append(
            f'<label><input type="checkbox" data-case="{case_id}" '
            f"{'checked' if enabled else 'disabled'}>{case_id.removeprefix('train-')} rows</label>"
        )
        stages = obj(case["stages"]) if case["stages"] is not None else {}
        quality = obj(case["quality"]) if case["quality"] is not None else {}
        training = obj(stages["training"]) if "training" in stages else {}
        prediction = obj(stages["prediction"]) if "prediction" in stages else {}
        row = [
            case_id.removeprefix("train-"),
            escaped(case["status"]),
            escaped(case["group"]) if case["group"] is not None else "—",
            display(training.get("mean_seconds"), scale=1000),
            display(prediction.get("median_seconds"), scale=1000),
            display(quality.get("accuracy"), scale=100, suffix="%"),
            display(quality.get("baseline_accuracy"), scale=100, suffix="%"),
            display(quality.get("accuracy_delta"), scale=100, suffix=" pp"),
        ]
        table.append(
            '<tr><th scope="row">'
            + row[0]
            + "</th>"
            + "".join(f"<td>{v}</td>" for v in row[1:])
            + "</tr>"
        )
        messages: list[str] = []
        if case["reason"] is not None:
            messages.append(str(case["reason"]))
        messages.extend(str(warning) for warning in items(case["warnings"]))
        if messages:
            table.append(
                '<tr><td colspan="8"><div class="warning">'
                + "<br>".join(escaped(message) for message in messages)
                + "</div></td></tr>"
            )
        details.append(
            f"<details><summary>{case_id}: samples and saved evidence</summary>"
            "<p>Durations below are seconds. A failed attempt can retain completed stages; "
            "these are not a successful full run. Prediction samples belong to one fitted model.</p>"
            f'<pre id="case-evidence-{index}">{escaped(json.dumps(case, indent=2, allow_nan=False))}</pre></details>'
        )
    script_hash = base64.b64encode(hashlib.sha256(SCRIPT.encode()).digest()).decode()
    csp = (
        "default-src 'none'; script-src 'sha256-" + script_hash + "'; "
        "style-src 'unsafe-inline'; img-src 'none'; connect-src 'none'; "
        "font-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'"
    )
    group_note = (
        "Multiple compatibility groups are present. Explore one group at a time; "
        "they do not share all measurement conditions."
        if len(groups) > 1
        else "Only validated successful cases enter the chart. Every requested case remains below."
    )
    payload = serialized({"cases": cases})
    technical = escaped(
        json.dumps(
            {
                "comparison_id": summary["comparison_id"],
                "context": context,
                "groups": summary["groups"],
                "generation_seconds": summary["generation_seconds"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{escaped(csp)}">
<title>Random forest · Proof of concept</title><style>{CSS}</style></head><body><main>
<header><div class="eyebrow">Proof of concept / local synthetic workload</div>
<h1>What changes when a model<br>has more examples to learn from?</h1>
<p class="lede">Explore a small synthetic random-forest workload. These observations are not a validated hardware benchmark.</p>
<div class="meta">Host: {escaped(context["host_label"])} · Evidence: {escaped(context["provenance"])}
<br>Comparison: {escaped(summary["comparison_id"])}</div></header>
<div class="cards"><div class="card"><strong>{valid} / {len(cases)}</strong><span>valid completed cases</span></div>
<div class="card"><strong>16</strong><span>features per example</span></div>
<div class="card"><strong>2,048</strong><span>held-out test examples</span></div></div>
<section class="panel intro" aria-labelledby="question"><h2 id="question">One question, three training sizes</h2>
<p>Each case builds a fresh forest of 32 decision trees, with a maximum depth of 8.
Only the amount of training data changes: 1,024, 4,096 or 16,384 examples.
Each model is then checked against the same separate test set.</p>
<details><summary>New to machine learning? Start here</summary>
<p>A <strong>row</strong> is one example; its 16 <strong>features</strong> are the numbers the model can use.
A random forest combines decisions from many trees. <strong>Training</strong> builds those trees;
<strong>prediction</strong> uses them to classify new examples. These are different jobs with different timings.</p>
<p>The test examples are held out of training. Here their labels follow a deliberately simple synthetic rule;
accuracy on this task does not promise accuracy on photographs, text, games or real-world data.</p></details></section>
<section class="panel" aria-labelledby="explore"><h2 id="explore">Explore the results</h2>
<p class="muted">{escaped(group_note)}</p>
<div id="interactive" hidden><div class="controls">
<label>What to compare<select id="metric"><option value="training">Training time</option>
<option value="prediction">Prediction latency</option><option value="accuracy">Accuracy vs baseline</option></select></label>
<label>Prediction statistic<select id="statistic"><option value="median">Median</option><option value="mean">Mean</option></select></label>
<label>Compatible conditions<select id="group">{options}</select></label>
<button id="reset" type="button">Reset view</button></div>
<fieldset><legend>Training sizes shown in the chart</legend><div class="case-controls">{"".join(controls)}</div></fieldset>
<p><label><input type="checkbox" id="samples">Show the five prediction calls</label></p>
<p id="metric-hint" class="note"></p>
<figure><div class="chart-wrap"><svg id="chart" role="img" aria-labelledby="svg-title" aria-describedby="chart-caption"></svg></div>
<div id="accuracy-key" class="key" hidden><span><i class="dot"></i>Forest accuracy (case colours)</span><span><i class="dot baseline"></i>Training-majority baseline</span></div>
<figcaption id="chart-caption" class="muted" aria-live="polite"></figcaption></figure></div>
<noscript>Interactive charts need JavaScript. The full results table, explanations and evidence below still work offline.</noscript>
<details><summary>How to read these charts</summary><p>Time charts use milliseconds (1,000 ms = 1 second).
Their axes start at zero and adjust to the selected cases. A shorter time bar means less time for this exact workload.
Accuracy charts always use a 0–100% scale.</p><p>The <strong>median</strong> is the middle prediction time;
the <strong>mean</strong> averages all five calls. Neither is an average of five independent training runs.
Dots show the calls themselves, without an invented confidence interval.</p>
<p>The baseline always chooses the most common training class. Accuracy minus baseline is reported in
<strong>percentage points (pp)</strong>. For example, 90% vs 50% is +40 pp.</p></details></section>
<section class="panel" aria-labelledby="all-results"><h2 id="all-results">Every case, including failures</h2>
<div class="table-wrap"><table><caption>Complete saved outcomes. Chart filters never hide rows here; prediction values are medians.</caption>
<thead><tr><th scope="col">Training rows</th><th scope="col">Status</th><th scope="col">Group</th>
<th scope="col">Fit (ms)</th><th scope="col">Prediction (ms)</th><th scope="col">Accuracy</th>
<th scope="col">Baseline</th><th scope="col">Difference</th></tr></thead><tbody>{"".join(table)}</tbody></table></div>
<details><summary>What does the status mean?</summary><p><strong>ok</strong> means the requested stages and output checks passed.
It does not guarantee useful accuracy. <strong>invalid_result</strong> means a data or output check failed;
<strong>error</strong> means an execution failure. <strong>unavailable</strong> means the required runtime could not load.
Interrupted, not-run, rejected and write-failed cases remain visible. <strong>malformed</strong> means the saved evidence
could not be validated; its measurements are excluded. Missing values are never treated as zero.</p></details></section>
<section class="panel"><h2>Keep the result in perspective</h2><p>This is one comparison on one recorded runtime,
not an overall computer score. Training sizes ran in ascending order. Background activity, cache and power state
can affect timing. Five prediction calls share one fitted model; they are not five training trials.</p>
<p>The 16 MiB budget estimates managed arrays only, not total process memory. There is no hard timeout.
One requested forest job does not guarantee one process thread. No GPU or NPU was benchmarked.</p>
<details><summary>Exactly what is timed?</summary><p>Data generation is measured once for the session.
Preparation copies the training input; initialization constructs a new estimator. Fit includes internal allocations.
Prediction includes the returned probability array, but excludes one warmup and output checks.
Evaluation calculates accuracy from the final output without another prediction.</p></details></section>
<section class="panel"><h2>Technical details</h2><p class="muted">For reproducibility and closer inspection.
This file contains machine and source metadata; review it before sharing. Markdown and original JSON remain the permanent evidence.</p>
{"".join(details)}<details><summary>Runtime, hardware, recipes and compatibility groups</summary><pre>{technical}</pre></details></section>
<footer>RF HTML viewer 1.0 · Generated from validated saved evidence · No server, analytics, uploads or external assets.
Opening this report does not run a benchmark. View changes do not modify the saved measurements.</footer>
<script id="report-data" type="application/json">{payload}</script><script>{SCRIPT}</script>
</main></body></html>'''


def export_html(directory: Path, output: Path) -> dict[str, object]:
    summary = summarize(directory)
    document = render_html(summary)
    if len(document.encode("utf-8")) > MAX_HTML_BYTES:
        raise ValueError("HTML report exceeds the 16 MiB output limit")
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(document)
    return summary


class Options(argparse.Namespace):
    comparison_dir: Path
    output: Path


def html_main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Export one saved RF comparison as offline interactive HTML."
    )
    parser.add_argument("comparison_dir", type=Path)
    parser.add_argument(
        "--output", type=Path, required=True, help="New .html file; parent directory must exist"
    )
    options = parser.parse_args(arguments, namespace=Options())
    if options.output.suffix.lower() != ".html":
        parser.error("Output must have an .html extension")
    try:
        summary = export_html(options.comparison_dir, options.output)
    except (OSError, ValueError, UnicodeError) as error:
        parser.exit(1, f"Could not export RF HTML: {error}\n")
    print(f"Open in your browser: {options.output.resolve()}")
    return 0 if all(obj(case)["status"] == "ok" for case in items(summary["cases"])) else 1
