# Engineering boundaries for the proof of concept

The working objective is a small, local demonstration with comprehensible outcomes. The existing numerical, RF and CNN paths are separate; a combined parent session is not yet implemented. Future research, services and hardware recommendations are product ideas in [POC_SCOPE.md](POC_SCOPE.md), not code requirements.

- Keep the existing family formats, CLI and meaningful checks when pruning or centralizing. Describe a changed feature when deliberately removing it; do not silently transform existing results or inputs.
- A trial is a fresh attempt; repeated prediction calls within it are samples. State the actual workload and timed boundary. Synthetic results do not establish general machine speed, research validity or real-world model quality. No RF-to-CNN combined score.
- Execution outcome, model quality and inclusion in a comparison are separate. Retain low-quality or partial evidence with an honest status; do not infer placement from discovered hardware or a successful exit code alone.
- Keep workloads bounded, work local, user files protected, and failure/unknown states visible. When an exposed workflow uses workers, prevent duplicate starts, preserve saved results when possible, and do not start another until the previous worker has exited. Existing termination does not establish a hard timeout.
- Preserve validation and escaping for imported reports and text rendered in HTML. Do not introduce background downloads, networking, hardware tuning or uploads without a separate request.
- Test actual changed paths. Unit tests cannot prove native hardware support; source execution cannot establish a portable package; historic evidence cannot prove the current candidate. Record the interpreter, outcome and limitations of real demonstrations.

The two retained `rf_chapter.py` and `cnn_chapter.py` adapters were uncommitted MVP work copied from the original project. They read family evidence; they are not a coordinator or a combined report. See [the migration record](MIGRATION.md) for what was kept and excluded.
