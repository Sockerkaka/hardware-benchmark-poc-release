"""Deterministic Markdown and local HTML from the report-owned summary only."""

import html
import json
from pathlib import Path

from ..reports.markdown import escape_text, table
from ..reports.rf_experiment_summary import (
    CaseSummary,
    Statistics,
    Summary,
    TrialRow,
    summarize,
    timing,
)
from ..reports.rf_validation import items, obj
from ..storage import save_result_json

CSS = """
:root{font-family:system-ui,sans-serif;color:#172b3a;background:#eef3f6}
body{margin:0}main{max-width:1160px;margin:auto;padding:28px}
h1{font-size:2.1rem;line-height:1.15}h2{margin-top:2rem}
.card,details,fieldset{background:white;border:1px solid #ccd8df;border-radius:10px;padding:18px;margin:16px 0}
.muted{color:#455c6b}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.93rem}
th,td{text-align:left;border-bottom:1px solid #ccd8df;padding:10px;vertical-align:top}
th{background:#e8f0f5}caption{text-align:left;font-weight:600;padding:10px 0}
label{display:inline-block;margin:8px 18px 8px 0}select,button{font:inherit;padding:8px}
button{cursor:pointer}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere}
:focus-visible{outline:3px solid #8c3b00;outline-offset:3px}
.chart svg{min-width:620px;width:100%;height:auto}.chart{overflow:auto}
.point{fill:#16668b;stroke:white;stroke-width:1.5}.range{stroke:#16668b;stroke-width:2}
.mean{stroke:#102c3b;stroke-width:4}.baseline{fill:#a84220}
.sample{fill:none;stroke:#657885}.grid{stroke:#dce4e9}.axis{fill:#344c5b;font-size:12px}
[hidden]{display:none!important}.badge{font-weight:700}.warning{border-left:4px solid #b15315;padding-left:12px}
@media(max-width:650px){main{padding:14px}h1{font-size:1.65rem}}
"""
SCRIPT = """
(()=>{'use strict';
const group=document.querySelector('#group');
const sizes=[...document.querySelectorAll('input[data-size-control]')];
const samples=document.querySelector('#samples');
function update(){
 document.querySelectorAll('[data-chart-group]').forEach(e=>{e.hidden=e.dataset.chartGroup!==group.value;});
 document.querySelectorAll('[data-plot-size]').forEach(e=>{
  const box=sizes.find(b=>b.value===e.dataset.plotSize);
  e.style.display=box && box.checked?'':'none';
 });
 document.querySelectorAll('.sample').forEach(e=>{e.style.display=samples.checked?'':'none';});
 document.querySelector('#selection').textContent=
  `Chart selection: ${sizes.filter(b=>b.checked).map(b=>b.value).join(', ') || 'no'} training rows. All trial outcomes remain in the table.`;
}
group.addEventListener('change',update);sizes.forEach(e=>e.addEventListener('change',update));
samples.addEventListener('change',update);
document.querySelector('#reset').addEventListener('click',()=>{group.selectedIndex=0;sizes.forEach(e=>{e.checked=true;});samples.checked=false;update();});
update();})();
"""


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def shown(value: object, scale: float = 1) -> str:
    return "Not available" if value is None else f"{float(str(value)) * scale:.4g}"


def metric_stats(case: CaseSummary, key: str) -> Statistics:
    metrics: dict[str, Statistics] = {
        "training_seconds": case["training_seconds"],
        "prediction_trial_medians_seconds": case["prediction_trial_medians_seconds"],
        "accuracy": case["accuracy"],
        "baseline_accuracy": case["baseline_accuracy"],
        "accuracy_delta": case["accuracy_delta"],
    }
    return metrics[key]


def stat_value(case: CaseSummary, key: str, field: str) -> object:
    values: dict[str, object] = dict(metric_stats(case, key))
    return values[field]


def selection_description(summary: Summary) -> str:
    profile = obj(summary["plan"]["profile"])
    sizes = ", ".join(str(size) for size in sorted({row["rows"] for row in summary["trials"]}))
    varied = "; ".join(summary["varied"]) or "None; one size and one trial"
    return f"Selected training rows: {sizes}. Requested trials per size: {profile['trials_per_size']}. Varied: {varied}."


def recorded_context(summary: Summary) -> list[str]:
    context = summary["context"]
    if context is None:
        return ["Session hardware/runtime context is unavailable. See per-trial recorded context."]
    hardware = obj(context["hardware"])
    devices = [obj(value) for value in items(hardware["devices"])]
    cpus = ", ".join(str(d["name"]) for d in devices if d["device_type"] == "cpu") or "Unknown"
    versions = obj(obj(context["runtime"])["versions"])
    return [
        f"Recorded host: {context['host_label']}; evidence: {context['provenance']}; CPU: {cpus}.",
        f"Recorded runtime: Python {versions['python']}, NumPy {versions['numpy']}, scikit-learn {versions['scikit-learn']}; architecture: {versions['architecture']}.",
        f"Source revision: {context['source_revision']}. Full source hashes and runtime thread metadata are in the evidence details.",
        "n_jobs=1 is the forest setting, not a verified whole-process thread limit. GPU inventory does not indicate GPU execution.",
    ]


def trial_values(row: TrialRow) -> tuple[str, str, str, str, str]:
    measurement = row["measurement"]
    if measurement is None:
        return ("Not available", "Not available", "Not available", "Not available", "Not available")
    stages = obj(measurement["stages"])
    fit = (
        shown(obj(stages["training"])["median_seconds"], 1000)
        if "training" in stages
        else "Not available"
    )
    predict = (
        shown(obj(stages["prediction"])["median_seconds"], 1000)
        if "prediction" in stages
        else "Not available"
    )
    calls = (
        str(len(items(obj(stages["prediction"])["samples_seconds"])))
        if "prediction" in stages
        else "0"
    )
    quality = obj(measurement["quality"]) if measurement["quality"] is not None else {}
    return (
        fit,
        predict,
        calls,
        shown(quality.get("accuracy"), 100),
        shown(quality.get("baseline_accuracy"), 100),
    )


def render_markdown(summary: Summary) -> str:
    lines = [
        "# Configurable random-forest experiment",
        "",
        summary["question"],
        "",
        f"Profile: {escape_text(obj(summary['plan']['profile'])['name'])}",
        "",
        f"Session: {escape_text(summary['session_id'])}",
        "",
        selection_description(summary),
        "",
        "Fixed: 16 float32 features, PCG64 seeds "
        "42/43, 2048 held-out rows, 32 trees, depth <= 8, model seed 314159, n_jobs=1, "
        "one untimed prediction warmup and five timed prediction calls per trial.",
        "",
        *recorded_context(summary),
        "",
        "Fit timing measures model.fit, excluding data generation, preparation, initialization and external checks. "
        "Prediction timing measures one predict_proba call on all 2048 held-out rows, including its output allocation. "
        "Warmup, external validation and checkpoint writes are excluded. Shared generation time is session evidence, not a per-trial observation.",
        "",
        "## Coverage and individual observations",
        "",
        "Times are milliseconds. A trial is one attempted fresh fit. Prediction median summarizes "
        "calls within that trial. Non-success measurements are partial evidence, excluded from aggregates.",
        "",
    ]
    lines += table(
        (
            "Trial",
            "Rows",
            "Repeat",
            "Status",
            "Included",
            "Fit ms",
            "Prediction median ms",
            "Calls",
            "Accuracy %",
            "Baseline %",
            "Reason",
        ),
        (
            (
                r["index"],
                r["rows"],
                r["repetition"],
                r["status"],
                r["included"],
                *trial_values(r),
                r["reason"] or "—",
            )
            for r in summary["trials"]
        ),
    )
    lines.extend(
        [
            "## Compatible-case summaries",
            "",
            "n/N is successful trials in this group / all requested trials at that size. "
            "Mean, median, range and sample SD summarize only the listed trial indices. "
            "Prediction aggregates use one median per trial, never all calls pooled together.",
            "",
        ]
    )
    lines += table(
        (
            "Group",
            "Rows",
            "Trials n/N",
            "Indices",
            "Measure",
            "Mean",
            "Median",
            "Min",
            "Max",
            "Sample SD",
        ),
        (
            (
                case["group"][:12],
                case["rows"],
                f"{case['successful_trials']}/{case['requested_trials']}",
                ", ".join(map(str, case["observation_indices"])),
                label,
                *(
                    shown(stat_value(case, key, field), scale)
                    for field in ("mean", "median", "minimum", "maximum", "sample_sd")
                ),
            )
            for case in summary["cases"]
            for key, label, scale in (
                ("training_seconds", "Fit ms", 1000),
                ("prediction_trial_medians_seconds", "Per-trial prediction median ms", 1000),
                ("accuracy", "Accuracy %", 100),
                ("baseline_accuracy", "Baseline %", 100),
                ("accuracy_delta", "Accuracy delta percentage points", 100),
            )
        ),
    )
    if not summary["cases"]:
        lines += ["No successful compatible observations; no summary statistics are available.", ""]
    lines += ["## Limits and diagnostics", ""]
    lines += [f"- {escape_text(v)}" for v in summary["limitations"] + summary["warnings"]]
    for row in summary["trials"]:
        lines += [f"- Trial {row['index']}: {escape_text(v)}" for v in row["warnings"]]
    lines += [
        "",
        "## Raw evidence and fixed context",
        "",
        "Includes hardware, versions, source identities, dataset hashes, exact recipe, raw "
        "timings, per-trial quality and comparison-group conditions. Missing values remain null.",
        "",
        "```json",
        json.dumps(summary, indent=2, ensure_ascii=True, allow_nan=False),
        "```",
        "",
    ]
    return "\n".join(lines)


def chart(summary: Summary, group: str, metric: str) -> str:
    cases = [case for case in summary["cases"] if case["group"] == group]
    selected = [row for row in summary["trials"] if row["included"] and row["group"] == group]
    key = {
        "training": "training_seconds",
        "prediction": "prediction_trial_medians_seconds",
        "quality": "accuracy",
    }[metric]
    scale = 100 if metric == "quality" else 1000
    values = [value * scale for case in cases for value in metric_stats(case, key)["observations"]]
    if metric == "prediction":
        values += [
            float(str(v)) * 1000
            for row in selected
            if row["measurement"] is not None
            for v in items(timing(row["measurement"], "prediction")["samples_seconds"])
        ]
    ceiling = 100.0 if metric == "quality" else max(values + [0.001]) * 1.12
    label = {
        "training": "Training: one fit per trial (ms)",
        "prediction": "Prediction: one median per trial (ms)",
        "quality": "Held-out quality: accuracy and majority baseline (%)",
    }[metric]
    pieces = [
        f'<div class="chart"><svg viewBox="0 0 760 310" role="img" aria-label="{label}">',
        f"<title>{label}</title>",
    ]
    for tick in range(5):
        value = ceiling * tick / 4
        y = 250 - 200 * tick / 4
        pieces += [
            f'<line class="grid" x1="75" x2="730" y1="{y}" y2="{y}"/>',
            f'<text class="axis" x="65" y="{y + 4}" text-anchor="end">{value:.3g}</text>',
        ]
    for i, case in enumerate(cases):
        x = 150 + i * (500 / max(len(cases) - 1, 1))
        stats = metric_stats(case, key)
        pieces += [
            f'<g data-plot-size="{case["rows"]}">',
            f'<text class="axis" x="{x}" y="275" text-anchor="middle">{case["rows"]} rows</text>',
        ]
        for j, value in enumerate(stats["observations"]):
            px = x + (j - (stats["n"] - 1) / 2) * 16
            y = 250 - value * scale / ceiling * 200
            index = case["observation_indices"][j]
            pieces.append(
                f'<circle class="point" cx="{px}" cy="{y}" r="5"><title>Trial {index}: {value * scale:.6g}</title></circle>'
            )
            if metric == "prediction":
                row = next(r for r in selected if r["index"] == index)
                if row["measurement"] is not None:
                    for call, sample in enumerate(
                        items(timing(row["measurement"], "prediction")["samples_seconds"]), 1
                    ):
                        sy = 250 - float(str(sample)) * 1000 / ceiling * 200
                        pieces.append(
                            f'<circle class="sample" cx="{px}" cy="{sy}" r="3"><title>Trial {index}, within-trial call {call}: {float(str(sample)) * 1000:.6g} ms</title></circle>'
                        )
            if metric == "quality":
                baseline = case["baseline_accuracy"]["observations"][j] * 100
                by = 250 - baseline / ceiling * 200
                pieces.append(
                    f'<rect class="baseline" x="{px - 3}" y="{by - 3}" width="6" height="6"><title>Trial {index} baseline: {baseline:.5g}%</title></rect>'
                )
        if stats["n"]:
            lo = 250 - float(str(stats["minimum"])) * scale / ceiling * 200
            hi = 250 - float(str(stats["maximum"])) * scale / ceiling * 200
            mean = 250 - float(str(stats["mean"])) * scale / ceiling * 200
            pieces += [
                f'<line class="range" x1="{x + 32}" x2="{x + 32}" y1="{lo}" y2="{hi}"/>',
                f'<line class="mean" x1="{x + 25}" x2="{x + 39}" y1="{mean}" y2="{mean}"><title>Mean of {stats["n"]} trial observations</title></line>',
            ]
        pieces.append("</g>")
    pieces += [f'<text class="axis" x="75" y="22">{label}</text>', "</svg></div>"]
    return "".join(pieces)


def render_html(summary: Summary) -> str:
    profile = obj(summary["plan"]["profile"])
    sizes = sorted({row["rows"] for row in summary["trials"]})
    options = "".join(
        f'<option value="{esc(g["id"])}">Group {i + 1} · {esc(str(g["id"])[:12])}</option>'
        for i, g in enumerate(summary["groups"])
    )
    sections: list[str] = []
    for i, group in enumerate(summary["groups"]):
        sections.append(
            f'<section data-chart-group="{esc(group["id"])}"><h3>Group {i + 1}</h3>'
            f"<p>{esc(group['reason'])}</p>"
            + "".join(
                chart(summary, str(group["id"]), metric)
                for metric in ("training", "prediction", "quality")
            )
            + "</section>"
        )
    rows: list[str] = []
    details: list[str] = []
    for row in summary["trials"]:
        values = (
            row["index"],
            row["rows"],
            row["repetition"],
            row["status"],
            "Included" if row["included"] else "Excluded / incomplete",
            *trial_values(row),
            row["reason"] or "—",
        )
        rows.append("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in values) + "</tr>")
        details.append(
            f"<details><summary>Trial {row['index']} · {esc(row['status'])} · raw samples and quality</summary>"
            f"<p>{esc('; '.join(row['warnings']) or 'No additional warnings')}</p>"
            f"<pre>{esc(json.dumps(row, indent=2, ensure_ascii=False))}</pre></details>"
        )
    stats_rows: list[str] = []
    for case in summary["cases"]:
        for key, label, scale in (
            ("training_seconds", "Fit ms", 1000),
            ("prediction_trial_medians_seconds", "Per-trial prediction median ms", 1000),
            ("accuracy", "Accuracy %", 100),
            ("baseline_accuracy", "Baseline %", 100),
            ("accuracy_delta", "Accuracy delta (percentage points)", 100),
        ):
            values = (
                case["group"][:12],
                case["rows"],
                f"{case['successful_trials']}/{case['requested_trials']}",
                ", ".join(map(str, case["observation_indices"])),
                label,
                *(
                    shown(stat_value(case, key, field), scale)
                    for field in ("mean", "median", "minimum", "maximum", "sample_sd")
                ),
            )
            stats_rows.append("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in values) + "</tr>")
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>RF experiment · {esc(profile["name"])}</title><style>{CSS}</style></head><body><main>
<p class="muted">PROOF OF CONCEPT · SYNTHETIC RF · LOCAL EVIDENCE</p><h1>{esc(profile["name"])}</h1>
<p>{esc(summary["question"])}</p>
<div class="card"><strong>{sum(r["included"] for r in summary["trials"])} / {len(summary["trials"])} successful trials included</strong>
<p>{esc(selection_description(summary))} Fixed: 16 float32 features; PCG64 seeds 42/43;
2048 held-out rows; 32 trees, depth ≤ 8, model seed 314159 and n_jobs=1; one untimed prediction warmup and five measured calls per trial.</p>
<p>Each trial constructs and trains a fresh model. Prediction calls reuse that model.
The held-out quality score and training-majority baseline are separate from speed.</p></div>
<details open><summary>Recorded hardware and runtime</summary>
{"".join(f"<p>{esc(v)}</p>" for v in recorded_context(summary))}</details>
<details><summary>What do the timings include?</summary><p>Fit measures model.fit, including internal conversions and allocations.
It excludes data generation, preparation, initialization and external checks. Prediction measures one predict_proba call
on all 2048 held-out rows, including output allocation. Warmup, validation and checkpoint writes are excluded.
Shared generation is measured once per session, not once per trial. Quality evaluation uses the final validated probabilities,
without another hidden prediction.</p></details>
<h2>Observations and spread</h2>
<fieldset><legend>Chart selection · tables always show all trials</legend>
<label>Compatibility group <select id="group">{options or '<option value="">No successful group</option>'}</select></label>
{"".join(f'<label><input type="checkbox" data-size-control value="{size}" checked>{size} rows</label>' for size in sizes)}
<label><input id="samples" type="checkbox">Show within-trial prediction calls</label>
<button id="reset" type="button">Reset chart selection</button><p id="selection" aria-live="polite"></p></fieldset>
<p>Blue dots: individual trial observations. Dark tick: mean. Vertical line: observed minimum–maximum,
not a confidence interval. Orange squares: majority baseline. Hollow dots (optional): calls within
one model. Time axes are linear, zero-based milliseconds and scale per group/metric; quality is 0–100%.</p>
<noscript><p>JavaScript is disabled. All charts, tables, raw samples and explanations remain available.</p></noscript>
{"".join(sections) or "<p>No successful compatible observations. No variation or successful measurements can be plotted.</p>"}
<h2>Every planned trial</h2><p>Non-success measurements below are completed partial stages only;
they are excluded from success aggregates. Missing measurements are never zero.</p>
<div class="scroll"><table id="trials"><caption>One row per independent planned training attempt</caption>
<thead><tr>{"".join(f'<th scope="col">{h}</th>' for h in ("Trial", "Rows", "Repeat", "Status", "Aggregation", "Fit ms", "Prediction median ms", "Calls", "Accuracy %", "Baseline %", "Reason"))}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<h2>Which observations do the statistics summarize?</h2>
<p>n/N = successful trials in this compatibility group / all requested trials at this size.
The listed indices identify every contributing trial. Prediction statistics summarize one median
per trial, not all prediction calls pooled together. Sample SD uses n−1 and is unavailable for one trial.
The quality delta is accuracy minus baseline in percentage points.</p>
<div class="scroll"><table><caption>Successful compatible observations only</caption><thead><tr>
{"".join(f'<th scope="col">{h}</th>' for h in ("Group", "Rows", "Trials n/N", "Trial indices", "Measure", "Mean", "Median", "Min", "Max", "Sample SD"))}
</tr></thead><tbody>{"".join(stats_rows)}</tbody></table></div>
<h2>Interpretation limits and diagnostics</h2><ul>
{"".join(f"<li>{esc(v)}</li>" for v in summary["limitations"] + summary["warnings"])}</ul>
<h2>Inspect evidence</h2>{"".join(details)}
<details><summary>Hardware, runtime, fixed recipe, dataset identity and comparison groups</summary>
<p>These are recorded values from the saved experiment. Export does not discover this computer.</p>
<pre>{esc(json.dumps({k: summary[k] for k in ("session_id", "plan", "context", "datasets", "groups")}, indent=2, ensure_ascii=False))}</pre></details>
</main><script>{SCRIPT}</script></body></html>"""
    if len(document.encode("utf-8")) > 16 * 1024 * 1024:
        raise ValueError("HTML exceeds the 16 MiB export limit")
    return document


def export(folder: Path, output: Path) -> Summary:
    """Create a new directory; never write into the source evidence or overwrite exports."""
    if output.resolve() == folder.resolve() or folder.resolve() in output.resolve().parents:
        raise ValueError("Choose an export directory outside the source evidence")
    summary = summarize(folder)
    markdown = render_markdown(summary)
    document = render_html(summary)
    output.mkdir(parents=True, exist_ok=False)
    save_result_json(summary, output / "summary.json")
    (output / "report.md").write_text(markdown, encoding="utf-8", newline="\n")
    (output / "report.html").write_text(document, encoding="utf-8", newline="\n")
    return summary
