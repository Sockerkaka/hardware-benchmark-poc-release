# Proof-of-concept scope and product vision

**Owner direction, 2026-11-11:** build a compact working proof of concept, not a research-grade benchmark product. This document separates what the imported source contains, what the proof of concept needs, and what might be valuable in a future product. It replaces no facts with invented results and is not evidence that the new repository has passed tests.

## 1. Current source and validation status

The source imported from the original project has separate NumPy CPU, synthetic random-forest, and CPU CNN paths, local reports and a desktop entry point. A fresh local check ran the NumPy CPU and RF CLI paths and their offline reports; the automated suite passed. Optional PyTorch CNN, the visible GUI, a clean installation and portable package remain unverified. Details and environment are in [VERIFICATION.md](VERIFICATION.md). Historical reports and packaging evidence belong to the original project and a specific past candidate; do not promote them or the mere presence of files as fresh acceptance.

The combined serial RF→CNN session, shared live supervisor and single combined report are future work. Do not show separate historical RF and CNN runs as a single completed session. A discovered accelerator is not evidence that a workload ran on it.

## 2. Proof-of-concept outcome

A person can start a bounded local workload, see what is being run and whether it completes, stops or fails, and inspect a concise local result. One working workload end to end is the first usable demonstration. If a shared RF→CNN journey is achievable with the remaining time and without weakening the safeguards below, it is a valuable additional slice; otherwise retain honest separate paths. No particular model family, number of tests, cross-machine comparison, server or production deployment is needed solely to make the concept valid.

**Minimum demonstration checks for whichever path is shown:**

1. Run the actual workload locally with declared inputs and a new output location. Say which device/runtime was actually used or mark it unknown.
2. Show a clear completed, stopped or failed state. Save or display an understandable result with its workload, units and basic limits. If work is synthetic, say so near the result.
3. Exercise a representative invalid input or error and the existing stop behavior where a stop control is exposed. Preserve already-completed evidence and never claim an unverified immediate-stop or hard timeout.
4. Reopen the produced output locally. If a path is advertised as a packaged desktop app, also test that exact extracted package; a source run is not a package test.
5. Record the actual checks and gaps for this repository. Do not replace real failures with examples or inherited success claims.

These checks are sized for a proof of concept. They do not certify research quality, general hardware rankings, production security, accessibility across users, or support for untested machines.

## 3. Pruning and centralization

The original project and its documentation remain intact. In the **new** repository, keep only materials that serve its runnable paths, concise active instructions, tests needed to establish those paths, provenance/licensing, and a brief vision. Remove or exclude copied generated benchmark results, caches, historical build artifacts and duplicate or superseded planning material from the new working tree when they are not needed to run, test, or explain the proof of concept. Test fixtures are different from historical benchmark results: retain small fixtures required by surviving tests, or intentionally update those tests and verify behavior when replacing them. Never make a failed test disappear simply by deleting its required data.

Before deleting a copied code module, inspect imports, entry points, package resources and tests; remove an orphan only when the retained flows do not need it. A small amount of repeated code is preferable to merging different workload semantics during a rushed refactor. Prefer one active source of truth for product scope and one short guide to running the software over parallel roadmaps. Record any removed working functionality or support in a migration note. The user explicitly wants pruning, but the chosen runnable paths must still work.

Generated results are local artifacts, not checked-in product assets. Keep any personal or competition evidence that must be retained in the original project or a separately managed evidence location. Do not claim the new repository provides a backup for ignored files. If the new repository retains Git history, removing a file from its current checkout does not remove it from old commits; review history and permissions before sharing.

### Concrete pruning and centralization follow-ups

**Already done in this repository:** remove the archived run/diary corpus, old planning copies and source-local design documents from the current tree; retain their original project and Git history. Remove the obsolete cleanup utility and its dedicated test, plus a manual helper tied to historical artifact paths. The two retained chapter adapters now share identical `Metric` and `Statistics` types; their family-specific execution, validation and quality semantics remain separate.

**Next code simplification candidates, not completed features:**

1. Make one clear start → progress → result journey around an existing family. Inspect the separate desktop controllers and profile windows before replacing repeated UI plumbing; keep stop and failure behavior intact. A combined RF→CNN session is optional and is not currently implemented.
2. Review the separate CLI entry points and report renderers for duplication. Share a small common function only when its inputs and meaning are actually the same. Retire a route or export format only as an explicit scoped change, update its callers and tests, and state the lost capability; do not silently break an existing command.
3. Keep only dependency extras needed by the paths the proof of concept actually exposes. The current RF, NumPy CNN and optional PyTorch CNN code is connected to CLI/GUI routes, so removing an entire family is a product-scope change, not removal of a proven orphan.
4. Decide whether to replace the small historical report fixtures with wholly synthetic fixtures. Preserve their validation and renderer tests, update the goldens deliberately, and distinguish simulated data from measured results. The bulk archived results are already absent from the new working tree.

Do not turn these review candidates into a prerequisite list for a first local demonstration. Start with the smallest specific change that improves the chosen journey, and keep existing features and validations working until their removal is explicitly within the task's scope.

## 4. Lean engineering safeguards

- Bounded inputs; no automatic driver installation, hardware tuning, data downloads or external uploads.
- Local writes use new, app-owned destinations; surface input and storage failures instead of showing false success or overwriting earlier evidence.
- Do not present simulated, missing, partial or failed results as successful measurements. Keep workload, units, execution target and quality status distinct.
- If a child process is launched, prevent duplicate starts and do not launch another until the previous one is known to have exited. Keep committed results on late cancellation where possible. A test watchdog is not an application timeout guarantee.
- Validate imported data and escape untrusted report content when those features are exposed. Unknown device placement or unavailable metrics remain unknown.
- For code changes, run focused tests and applicable lint/type checks. A release or shared package needs checks of the actual artifact and a human walkthrough. Tests and safeguards should match the paths we ship, not every imaginable future capability.

## 5. Future product: stakeholder presentation only

The possible value for engineers, researchers, hardware buyers and teams—including a later web service, database, webhooks and part-picker—is in [PRODUCT_VISION.md](PRODUCT_VISION.md). These are hypotheses and pitch concepts, not current features, promises or proof-of-concept implementation requirements.

## 6. Definition of done and next decision

The proof of concept is ready to demonstrate when its selected journey runs on the stated environment, provides an understandable truthful outcome, survives the relevant basic checks, and can be explained by its owner. The codebase should have a short README, this scope/vision, a targeted test set and a compact migration/provenance note. Identify the next most valuable product improvement only after that demonstration is real.
