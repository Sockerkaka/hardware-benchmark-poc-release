"""Small native starting interface; all benchmark work stays outside the GUI process."""

import os
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING

from .controller import Controller

if TYPE_CHECKING:
    from .custom_window import CustomWindow


def default_results() -> Path:
    return Path.home() / "HardwareBenchmark" / "Results"


class Application:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.controller = Controller()
        self.custom_window: CustomWindow | None = None
        self.closing = False
        self.presented = False
        root.title("ML Workload Explorer — Proof of Concept")
        root.geometry("760x700")
        root.minsize(720, 700)
        root.configure(background="#f3f6fa")
        style = ttk.Style(root)
        style.configure("TFrame", background="#f3f6fa")
        style.configure("TLabel", background="#f3f6fa", font=("Segoe UI", 11))
        style.configure("Title.TLabel", font=("Segoe UI", 23, "bold"))
        style.configure("TButton", font=("Segoe UI", 11), padding=9)
        pane = ttk.Frame(root, padding=20)
        pane.pack(fill="both", expand=True)
        ttk.Label(pane, text="ML workload proof of concept", style="Title.TLabel").pack(anchor="w")
        ttk.Label(pane, text="SYNTHETIC RANDOM FOREST · CPU", font=("Segoe UI", 11, "bold")).pack(
            anchor="w", pady=(12, 0)
        )
        ttk.Label(
            pane,
            text="Three small random forests learn from synthetic examples at three sizes.\n"
            "Each predicts the same 2,048 synthetic test examples. No settings are needed.",
            wraplength=660,
        ).pack(anchor="w", pady=(8, 12))
        ttk.Label(
            pane,
            text="CPU only · Works offline · Nothing is uploaded",
            wraplength=660,
        ).pack(anchor="w")
        ttk.Button(pane, text="What does this demo do?", command=self.explain).pack(
            anchor="w", pady=(6, 0)
        )
        self.custom_button = ttk.Button(pane, text="Custom profiles…", command=self.custom)
        self.custom_button.pack(anchor="w", pady=4)
        self.cnn_button = ttk.Button(
            pane, text="Synthetic CPU CNN profiles…", command=lambda: self.custom(cnn_workload=True)
        )
        self.cnn_button.pack(anchor="w", pady=4)
        ttk.Separator(pane).pack(fill="x", pady=10)
        ttk.Label(pane, text="Save results in").pack(anchor="w")
        self.folder = tk.StringVar(value=str(default_results()))
        location = ttk.Frame(pane)
        location.pack(fill="x", pady=5)
        ttk.Entry(location, textvariable=self.folder, state="readonly").pack(
            side="left", fill="x", expand=True
        )
        self.choose = ttk.Button(location, text="Choose folder…", command=self.choose_folder)
        self.choose.pack(side="right", padx=(8, 0))
        self.auto_open = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            pane, text="Open the HTML report when the demo finishes", variable=self.auto_open
        ).pack(anchor="w", pady=12)
        buttons = ttk.Frame(pane)
        buttons.pack(fill="x", pady=(0, 12))
        self.start_button = ttk.Button(buttons, text="Start demo", command=self.start)
        self.start_button.pack(side="left")
        self.cancel_button = ttk.Button(
            buttons, text="Cancel", command=self.cancel, state="disabled"
        )
        self.cancel_button.pack(side="left", padx=8)
        self.force_button = ttk.Button(
            buttons, text="Stop now", command=self.stop_now, state="disabled"
        )
        self.force_button.pack(side="left")
        self.bar = ttk.Progressbar(pane, mode="indeterminate")
        self.bar.pack(fill="x", pady=(0, 10))
        self.status = tk.StringVar(value="Ready — press Start demo.")
        ttk.Label(pane, textvariable=self.status, wraplength=660).pack(anchor="w")
        bottom = ttk.Frame(pane)
        bottom.pack(fill="x", pady=8)
        self.report_button = ttk.Button(
            bottom, text="Open report", command=self.open_report, state="disabled"
        )
        self.report_button.pack(side="left")
        self.folder_button = ttk.Button(
            bottom, text="Open results folder", command=self.open_folder
        )
        self.folder_button.pack(side="left", padx=8)
        ttk.Label(
            pane,
            text="Each run gets its own dated folder: report.html, report.md and\n"
            "benchmark_results.json, plus original evidence and a diagnostic log.",
            wraplength=660,
        ).pack(anchor="w")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(150, self.poll)

    def custom(self, *, cnn_workload: bool = False) -> None:
        if not self.controller.active:
            from .custom_window import CustomWindow

            if self.custom_window is not None and self.custom_window.window.winfo_exists():
                self.custom_window.window.focus_set()
                return
            self.custom_window = CustomWindow(
                self.root, Path(self.folder.get()), cnn_workload=cnn_workload
            )

    def explain(self) -> None:
        messagebox.showinfo(
            "About the proof of concept",
            "Three CPU random forests use synthetic data, fixed seeds, 16 numeric features, and one "
            "model thread. Training size changes; the 2,048-example test set stays fixed.\n\n"
            "This proof of concept measures a small synthetic workload, not overall computer performance. "
            "No GPU or network is used. Time varies by computer.\n\n"
            "The 16 MiB array estimate excludes model and runtime memory. "
            "Cancellation waits for the current stage; Stop now requests interruption. "
            "Completed evidence is kept when possible.",
            parent=self.root,
        )

    def choose_folder(self) -> None:
        path = filedialog.askdirectory(parent=self.root, title="Choose where results are saved")
        if path:
            self.folder.set(path)

    def start(self) -> None:
        if self.controller.active:
            return
        try:
            self.controller.start(Path(self.folder.get()))
        except (OSError, ValueError, TypeError) as error:
            self.status.set(f"Could not start: {error}")
            messagebox.showerror("Could not start demo", str(error), parent=self.root)
            return
        self.presented = False
        self.start_button.configure(state="disabled")
        self.choose.configure(state="disabled")
        self.custom_button.configure(state="disabled")
        self.cnn_button.configure(state="disabled")
        self.report_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.bar.start(14)
        self.status.set("Starting demo process…")

    def cancel(self) -> None:
        try:
            self.controller.cancel()
            self.cancel_button.configure(state="disabled")
            self.force_button.configure(state="normal")
        except OSError as error:
            messagebox.showerror("Cancellation request failed", str(error), parent=self.root)

    def stop_now(self) -> None:
        if messagebox.askyesno(
            "Stop immediately?",
            "The active stage will have no result.\nCompleted evidence is kept. Stop now?",
            parent=self.root,
        ):
            try:
                self.controller.stop_now()
            except OSError as error:
                messagebox.showerror("Could not stop", str(error), parent=self.root)

    def poll(self) -> None:
        try:
            if self.controller.active:
                self.status.set(self.controller.poll())
            if self.controller.outcome is not None and not self.presented:
                self.presented = True
                self.bar.stop()
                self.start_button.configure(state="normal")
                self.choose.configure(state="normal")
                self.custom_button.configure(state="normal")
                self.cnn_button.configure(state="normal")
                self.cancel_button.configure(state="disabled")
                self.force_button.configure(state="disabled")
                if self.controller.path and (self.controller.path / "report.html").exists():
                    self.report_button.configure(state="normal")
                self.status.set(self.controller.outcome["message"])
                if self.auto_open.get() and self.controller.outcome["status"] in (
                    "completed",
                    "partial",
                ):
                    self.open_report()
            if self.closing and not self.controller.active:
                self.root.destroy()
                return
        except (OSError, ValueError, TypeError) as error:
            self.status.set(
                f"Could not read or save session details: {error}. Open the results folder."
            )
        self.root.after(150, self.poll)

    def open_report(self) -> None:
        if self.controller.path is not None:
            try:
                if not webbrowser.open((self.controller.path / "report.html").resolve().as_uri()):
                    raise OSError("No default browser accepted the file")
            except OSError as error:
                messagebox.showerror(
                    "Open report manually", f"{error}\nUse Open results folder.", parent=self.root
                )

    def open_folder(self) -> None:
        path = self.controller.path or Path(self.folder.get())
        try:
            path.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(path)
            else:
                webbrowser.open(path.resolve().as_uri())
        except OSError as error:
            messagebox.showerror("Could not open results", f"{path}\n{error}", parent=self.root)

    def close(self) -> None:
        if (
            self.custom_window is not None
            and self.custom_window.window.winfo_exists()
            and self.custom_window.controller.active
        ):
            self.custom_window.close()
            return
        if not self.controller.active:
            self.root.destroy()
        elif messagebox.askyesno(
            "Demo running",
            "Cancel and close after the current stage?\nCompleted evidence will be kept.",
            parent=self.root,
        ):
            self.cancel()
            self.closing = True


def main() -> None:
    root = tk.Tk()
    Application(root)
    root.mainloop()
