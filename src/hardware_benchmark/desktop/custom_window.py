"""Bounded RF editor in a separate modal window; legacy Start stays unchanged."""

import json
import os
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

from ..experiments import torch_cnn_profiles as cnn
from ..experiments.rf_presets import presets
from ..experiments.rf_profiles import canonical, profile_directory
from ..reports.rf_validation import items
from .custom_controller import CustomController
from .profiles import ProfileEditor
from .torch_controller import TorchController


class CustomWindow:
    def __init__(self, parent: tk.Tk, results: Path, *, cnn_workload: bool = False) -> None:
        self.cnn_workload = cnn_workload
        self.cnn_profile = cnn.preset()
        self.cnn_plan: cnn.TorchCnnPlan | None = None
        self.window = tk.Toplevel(parent)
        self.window.title("Custom CPU CNN profiles" if cnn_workload else "Custom RF profiles")
        self.window.geometry("800x720")
        self.window.minsize(700, 650)
        self.window.transient(parent)
        self.window.grab_set()
        self.editor = ProfileEditor()
        self.controller = TorchController() if cnn_workload else CustomController()
        self.results = results
        self.closing = False
        self.presented = False
        pane = ttk.Frame(self.window, padding=16)
        pane.pack(fill="both", expand=True)
        ttk.Label(
            pane,
            text="Synthetic CPU CNN experiment" if cnn_workload else "Custom RF experiment",
            style="Title.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            pane, text="The beginner benchmark remains unchanged. Customize a copy below."
        ).pack(anchor="w")
        self.editable: list[ttk.Widget] = []
        actions = ttk.Frame(pane)
        actions.pack(fill="x", pady=8)
        for label, command in (
            ("Duplicate default", self.duplicate),
            ("Load saved / Import...", self.load),
            ("Save custom", self.save),
            ("Export...", self.export),
        ):
            button = ttk.Button(actions, text=label, command=command)
            button.pack(side="left", padx=2)
            self.editable.append(button)
        self.name = tk.StringVar()
        fields = ttk.Frame(pane)
        fields.pack(fill="x")
        ttk.Label(fields, text="Profile name").grid(row=0, column=0, sticky="w")
        entry = ttk.Entry(fields, textvariable=self.name, width=40)
        entry.grid(row=0, column=1, columnspan=3, sticky="ew")
        self.editable.append(entry)
        ttk.Label(fields, text="Training rows").grid(row=1, column=0, sticky="w")
        self.sizes: dict[int, tk.BooleanVar] = {}
        for column, size in enumerate((128, 256) if cnn_workload else (1024, 4096, 16384), 1):
            variable = tk.BooleanVar()
            self.sizes[size] = variable
            button = ttk.Checkbutton(fields, text=f"{size:,}", variable=variable)
            button.grid(row=1, column=column, sticky="w")
            self.editable.append(button)
        ttk.Label(fields, text="Independent trials per size").grid(row=2, column=0, sticky="w")
        self.trials = tk.StringVar()
        self.trial_choice = ttk.Combobox(
            fields, textvariable=self.trials, values=("1", "2", "3"), state="readonly", width=5
        )
        self.trial_choice.grid(row=2, column=1, sticky="w")
        self.editable.append(self.trial_choice)
        self.dataset_seed = tk.StringVar(value="42")
        self.model_seed = tk.StringVar(value="43")
        if cnn_workload:
            for row, (label, variable) in enumerate(
                (("Dataset seed", self.dataset_seed), ("Model seed", self.model_seed)), 3
            ):
                ttk.Label(fields, text=label).grid(row=row, column=0, sticky="w")
                seed_entry = ttk.Entry(fields, textvariable=variable, width=18)
                seed_entry.grid(row=row, column=1, sticky="w")
                self.editable.append(seed_entry)
        ttk.Label(
            pane,
            text=(
                "Fixed CNN: CPU | 16x16 synthetic images | float32 | 50 parameters | SGD 0.1\n"
                "100 epochs | batch 32 | threads requested 1/1 | five prediction samples\n"
                "Not real-world image-model performance. Seeds control data and independent model initialization."
                if cnn_workload
                else "Fixed: CPU | 16 features | float32 | 32 trees | depth 8 | one model thread\n"
                "Seeds: training 42, held-out 43, model 314159 | 2,048 held-out rows\n"
                "Each fresh model: one untimed prediction warmup, five timed prediction calls.\n"
                "Array budget is an estimate, not a process memory cap. No hard timeout."
            ),
        ).pack(anchor="w", pady=8)
        preview_button = ttk.Button(pane, text="Validate and preview", command=self.preview)
        preview_button.pack(anchor="w")
        self.editable.append(preview_button)
        # Keep the requested preview small so CNN fields do not clip the footer.
        self.preview_text = tk.Text(pane, height=4, wrap="word", state="disabled")
        self.preview_text.pack(fill="both", expand=True, pady=8)
        self.status = tk.StringVar(value="Duplicate the default or load a profile, then preview.")
        ttk.Label(pane, textvariable=self.status, wraplength=740).pack(anchor="w")
        controls = ttk.Frame(pane)
        controls.pack(fill="x", pady=8)
        self.run_button = ttk.Button(
            controls, text="Run previewed experiment", command=self.start, state="disabled"
        )
        self.run_button.pack(side="left")
        self.cancel_button = ttk.Button(
            controls, text="Cancel", command=self.cancel, state="disabled"
        )
        self.cancel_button.pack(side="left")
        self.stop_button = ttk.Button(
            controls, text="Stop now", command=self.stop, state="disabled"
        )
        self.stop_button.pack(side="left")
        self.report_button = ttk.Button(
            controls, text="Open report", command=self.open_report, state="disabled"
        )
        self.report_button.pack(side="left")
        footer = ttk.Frame(pane)
        footer.pack(fill="x")
        ttk.Button(footer, text="Open profile folder", command=self.open_profiles).pack(side="left")
        ttk.Button(footer, text="Open results", command=self.open_results).pack(side="left")
        ttk.Button(footer, text="Return to default", command=self.close).pack(side="right")
        for variable in [
            self.name,
            self.trials,
            self.dataset_seed,
            self.model_seed,
            *self.sizes.values(),
        ]:
            variable.trace_add("write", self.changed)
        self.populate()
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.after(150, self.poll)

    def changed(self, *args: str) -> None:
        self.editor.plan = None
        self.cnn_plan = None
        self.run_button.configure(state="disabled")
        self.show_preview("Settings changed. Validate and preview before running.")

    def show_preview(self, text: str) -> None:
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("1.0", text)
        self.preview_text.configure(state="disabled")

    def populate(self) -> None:
        data = self.editor.profile.wire()
        if self.cnn_workload:
            profile = self.cnn_profile.wire()
            self.name.set(str(profile["question"]))
            self.dataset_seed.set(str(profile["dataset_seed"]))
            self.model_seed.set(str(profile["model_seed"]))
            self.trials.set(str(profile["trials_per_case"]))
            for size, variable in self.sizes.items():
                variable.set(size in items(profile["training_sizes"]))
            return
        self.name.set(data["name"])
        self.trials.set(str(data["trials_per_size"]))
        for size, variable in self.sizes.items():
            variable.set(size in data["training_sizes"])

    def sync(self) -> None:
        if self.cnn_workload:
            value = self.cnn_profile.wire()
            value.update(
                {
                    "question": self.name.get(),
                    "dataset_seed": int(self.dataset_seed.get()),
                    "model_seed": int(self.model_seed.get()),
                    "training_sizes": [size for size, var in self.sizes.items() if var.get()],
                    "trials_per_case": int(self.trials.get()),
                }
            )
            self.cnn_plan = None
            self.cnn_profile = cnn.validate_profile(canonical(value))
            return
        self.editor.update(
            self.name.get(),
            [size for size, var in self.sizes.items() if var.get()],
            int(self.trials.get()),
        )

    def error(self, error: Exception) -> None:
        self.status.set(str(error))
        messagebox.showerror("Profile or storage error", str(error), parent=self.window)

    def duplicate(self) -> None:
        if self.cnn_workload:
            self.cnn_profile = cnn.preset()
            self.populate()
            return
        self.editor.profile = presets()["default"]
        self.populate()
        self.name.set("My custom RF profile")

    def load(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.window,
            initialdir=profile_directory(),
            filetypes=[("JSON profile", "*.json")],
        )
        if path:
            try:
                if self.cnn_workload:
                    self.cnn_plan = None
                    self.cnn_profile = cnn.load_profile(Path(path))
                else:
                    self.editor.load(Path(path))
                self.populate()
                self.status.set(f"Loaded {path}. Preview required.")
            except (OSError, ValueError, TypeError) as error:
                self.run_button.configure(state="disabled")
                self.error(error)

    def save_selected(self, destination: Path | None = None) -> Path:
        if not self.cnn_workload:
            return self.editor.save(destination)
        path = destination or profile_directory() / f"cnn-{uuid4().hex}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(self.cnn_profile.source + "\n")
        return path

    def save(self) -> None:
        try:
            self.sync()
            path = self.save_selected()
            self.run_button.configure(state="disabled")
            self.status.set(f"Saved new profile: {path}. Preview before running.")
        except (OSError, ValueError, TypeError) as error:
            self.error(error)

    def export(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.window,
            initialdir=profile_directory(),
            defaultextension=".json",
            filetypes=[("JSON profile", "*.json")],
        )
        if path:
            try:
                self.sync()
                self.save_selected(Path(path))
                self.run_button.configure(state="disabled")
                self.status.set(f"Exported new profile: {path}")
            except (OSError, ValueError, TypeError) as error:
                self.error(error)

    def preview(self) -> None:
        try:
            self.sync()
            if self.cnn_workload:
                self.cnn_plan = cnn.resolve(self.cnn_profile)
                plan = self.cnn_plan
            else:
                plan = self.editor.preview()
            self.show_preview(
                f"{len(plan.slots)} independent trials, {len(plan.slots) * 5} prediction timing samples.\n"
                "Runtime availability is checked by the worker; preview runs no workload.\n\n"
                + json.dumps(plan.wire(), indent=2)
            )
            self.run_button.configure(state="normal")
            self.status.set("Preview ready. Run uses this snapshot.")
        except (OSError, ValueError, TypeError) as error:
            self.error(error)

    def start(self) -> None:
        if self.controller.active or (
            self.cnn_plan is None if self.cnn_workload else self.editor.plan is None
        ):
            return
        try:
            if self.cnn_workload:
                if self.cnn_plan is None or not isinstance(self.controller, TorchController):
                    return
                self.controller.start_cnn(self.results, self.cnn_plan)
            else:
                if self.editor.plan is None:
                    return
                self.controller.start(self.results, self.editor.plan)
            self.presented = False
            for widget in self.editable:
                widget.state(["disabled"])
            self.run_button.configure(state="disabled")
            self.report_button.configure(state="disabled")
            self.cancel_button.configure(state="normal")
            self.status.set(self.controller.message)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            self.error(error)

    def cancel(self) -> None:
        self.controller.cancel()
        self.cancel_button.configure(state="disabled")
        self.stop_button.configure(state="normal")

    def stop(self) -> None:
        if messagebox.askyesno(
            "Stop now?",
            "Interrupt the active stage? Completed evidence is retained.",
            parent=self.window,
        ):
            self.controller.stop_now()

    def poll(self) -> None:
        if self.controller.active:
            self.status.set(self.controller.poll())
        if self.controller.outcome is not None and not self.presented:
            self.presented = True
            for widget in self.editable:
                widget.state(["!disabled"])
            self.trial_choice.configure(state="readonly")
            self.cancel_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")
            if self.controller.path and (self.controller.path / "reports/report.html").is_file():
                self.report_button.configure(state="normal")
            self.editor.plan = None
        if self.closing and not self.controller.active:
            self.window.destroy()
            return
        self.window.after(150, self.poll)

    def open_path(self, path: Path) -> None:
        try:
            if os.name == "nt":
                os.startfile(path)
            elif not webbrowser.open(path.resolve().as_uri()):
                raise OSError(f"Open manually: {path}")
        except OSError as error:
            self.error(error)

    def open_profiles(self) -> None:
        try:
            path = profile_directory()
            path.mkdir(parents=True, exist_ok=True)
            self.open_path(path)
        except OSError as error:
            self.error(error)

    def open_results(self) -> None:
        self.open_path(self.controller.path or self.results)

    def open_report(self) -> None:
        if self.controller.path:
            self.open_path(self.controller.path / "reports/report.html")

    def close(self) -> None:
        if not self.controller.active:
            self.window.destroy()
        elif messagebox.askyesno(
            "Experiment running",
            "Cancel and return to default after the current stage?",
            parent=self.window,
        ):
            self.cancel()
            self.closing = True
