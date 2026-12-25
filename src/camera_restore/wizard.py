"""First-run setup wizard for Camera Restore."""

from __future__ import annotations

import os
import queue
import sys
import threading
from pathlib import Path

from . import __version__, bootstrap, hardware, paths

MODEL_SPACE_GB = 2.2
RUNTIME_SPACE = {"macos": 1.6, "windows_cuda": 6.5, "other": 1.4}


def runtime_space_gb(summary: dict) -> float:
    """Disk space needed for the runtime itself (interpreter, packages, uv cache)."""
    plat = summary.get("platform", "").lower()
    if plat == "macos":
        return RUNTIME_SPACE["macos"]
    if plat == "windows" and summary.get("has_nvidia"):
        return RUNTIME_SPACE["windows_cuda"]
    return RUNTIME_SPACE["other"]


def same_filesystem(a: Path, b: Path) -> bool:
    """True when two folders are on the same volume."""
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return a.resolve().anchor.lower() == b.resolve().anchor.lower()


def space_needed_gb(summary: dict, install_dir: Path, models_dir: Path) -> float:
    """Total free space needed across the chosen folders."""
    runtime = runtime_space_gb(summary)
    if same_filesystem(install_dir, models_dir):
        return round(runtime + MODEL_SPACE_GB, 1)
    return round(runtime, 1)


def validate_folder(text: str, label: str) -> tuple[Path | None, str | None]:
    """Create and test-write a folder; return (path, error)."""
    raw = (text or "").strip()
    if not raw:
        return None, f"Choose a folder for {label}."
    path = Path(raw).expanduser()
    try:
        path = path.absolute()
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return None, f"{label} is not usable: {exc}"
    if not path.is_dir():
        return None, f"{label} is not a folder."
    probe = path / f".camera-restore-write-test-{os.getpid()}"
    try:
        probe.write_text("", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return None, f"{label} is not writable: {exc}"
    return path, None


class SetupWizard:
    """Multi-page Tkinter setup wizard."""

    def __init__(self, root) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.root = root
        self.home = paths.default_home()
        self.cfg = paths.load_config(self.home)
        self.summary = hardware.system_summary()
        self.queue: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self.running = False
        self.cancelling = False
        self.result: dict | None = None
        self._closing = False

        root.title("Camera Restore Setup")
        root.geometry("840x680")
        root.minsize(760, 620)
        icon = Path(__file__).resolve().parent / "assets" / "icon.png"
        if icon.is_file():
            try:
                self._icon = tk.PhotoImage(file=str(icon))
                root.iconphoto(True, self._icon)
            except tk.TclError:
                pass

        style = ttk.Style(root)
        if sys.platform != "darwin" and "clam" in style.theme_names():
            style.theme_use("clam")
        heading = ("Helvetica Neue", 26, "bold") if sys.platform == "darwin" else ("Segoe UI", 22, "bold")
        sub = ("Helvetica Neue", 13) if sys.platform == "darwin" else ("Segoe UI", 11)
        small = ("Helvetica Neue", 11) if sys.platform == "darwin" else ("Segoe UI", 9)
        style.configure("WizTitle.TLabel", font=heading)
        style.configure("WizSub.TLabel", font=sub)
        style.configure("WizSmall.TLabel", font=small)
        style.configure("WizStatus.TLabel", font=sub)
        style.configure("WizError.TLabel", font=small, foreground="#b00020")
        style.configure("WizOk.TLabel", font=sub, foreground="#166534")
        style.configure("WizPrimary.TButton",
                        font=("Helvetica Neue", 13, "bold") if sys.platform == "darwin"
                        else ("Segoe UI", 10, "bold"))
        self.small_font = small
        self.sub_font = sub

        self.container = ttk.Frame(root, padding=(26, 22, 26, 20))
        self.container.pack(fill="both", expand=True)
        self.container.columnconfigure(0, weight=1)
        self.container.rowconfigure(0, weight=1)
        self.pages: dict[str, ttk.Frame] = {}
        for name in ("welcome", "folders", "progress", "done"):
            frame = ttk.Frame(self.container)
            frame.grid(row=0, column=0, sticky="nsew")
            self.pages[name] = frame
        self._build_welcome()
        self._build_folders()
        self._build_progress()
        self._build_done()
        self.show("welcome")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(80, self._poll)

    # ---- pages ----
    def _build_welcome(self) -> None:
        tk, ttk = self.tk, self.ttk
        page = self.pages["welcome"]
        page.columnconfigure(0, weight=1)
        ttk.Label(page, text="Set up Camera Restore", style="WizTitle.TLabel").grid(
            row=0, column=0, sticky="w")
        ttk.Label(page, text="One-time setup. Everything heavy is downloaded automatically —\n"
                             "the setup app itself stays small.", style="WizSub.TLabel",
                  justify="left").grid(row=1, column=0, sticky="w", pady=(4, 16))

        info = ttk.LabelFrame(page, text="This computer", padding=(16, 12))
        info.grid(row=2, column=0, sticky="ew")
        info.columnconfigure(1, weight=1)
        ram = f"{self.summary['ram_gb']:.0f} GB RAM" if self.summary.get("ram_gb") else ""
        computer = " · ".join(x for x in (self.summary["platform"], self.summary["cpu"], ram) if x)
        rows = [
            ("Computer", computer),
            ("Graphics", self.summary["backend"]),
            ("Download", f"about {self.summary['download_estimate_gb']:.1f} GB "
                         "(AI runtime + models, fetched automatically)"),
            ("Disk space", f"about {space_needed_gb(self.summary, Path(self.cfg['install_dir']), Path(self.cfg['models_dir'])):.1f} GB "
                           "free where you install"),
        ]
        for row, (label, value) in enumerate(rows):
            ttk.Label(info, text=label + ":", style="WizSmall.TLabel").grid(
                row=row, column=0, sticky="nw", padx=(0, 12), pady=3)
            ttk.Label(info, text=value, justify="left").grid(row=row, column=1, sticky="w", pady=3)

        ttk.Label(page, text="You will choose where the models are downloaded and where restored "
                             "photos are saved on the next screen.\nAn internet connection is required.",
                  style="WizSmall.TLabel", justify="left").grid(row=3, column=0, sticky="w", pady=(14, 0))

        buttons = ttk.Frame(page)
        buttons.grid(row=4, column=0, sticky="ew", pady=(20, 0))
        buttons.columnconfigure(0, weight=1)
        ttk.Button(buttons, text="Quit", command=self.on_close).grid(row=0, column=0, sticky="w")
        ttk.Button(buttons, text="Continue →", style="WizPrimary.TButton",
                   command=lambda: self.show("folders")).grid(row=0, column=1, sticky="e")

    def _folder_row(self, parent, row: int, title: str, hint: str, attr: str) -> None:
        tk, ttk = self.tk, self.ttk
        ttk.Label(parent, text=title).grid(row=row * 2, column=0, columnspan=3, sticky="w",
                                           pady=(10 if row else 0, 0))
        var = tk.StringVar(value=self.cfg[attr])
        setattr(self, attr + "_var", var)
        entry = ttk.Entry(parent, textvariable=var)
        entry.grid(row=row * 2 + 1, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        button = ttk.Button(parent, text="Choose…",
                            command=lambda v=var, t=title: self._browse(v, t))
        button.grid(row=row * 2 + 1, column=2, sticky="e", padx=(8, 0), pady=(2, 0))
        ttk.Label(parent, text=hint, style="WizSmall.TLabel").grid(
            row=row * 2 + 2, column=0, columnspan=3, sticky="w", pady=(1, 0))

    def _build_folders(self) -> None:
        tk, ttk = self.tk, self.ttk
        page = self.pages["folders"]
        page.columnconfigure(0, weight=1)
        ttk.Label(page, text="Choose folders", style="WizTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(page, text="Pick where the app runtime, the downloaded AI models and your\n"
                             "restored photos live. You can change the photos folder anytime.",
                  style="WizSub.TLabel", justify="left").grid(row=1, column=0, sticky="w", pady=(4, 12))
        form = ttk.Frame(page)
        form.grid(row=2, column=0, sticky="ew")
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)
        self._folder_row(form, 0, "App & runtime folder",
                         "Python runtime and support files — created automatically.", "install_dir")
        self._folder_row(form, 1, "AI models download folder",
                         "About 1.8 GB of models are downloaded here automatically.", "models_dir")
        self._folder_row(form, 2, "Restored photos folder",
                         "Finished copies are saved here.", "output_dir")
        self.folder_message = tk.StringVar(value="")
        self.folder_message_label = ttk.Label(page, textvariable=self.folder_message,
                                              style="WizSmall.TLabel", wraplength=760,
                                              justify="left")
        self.folder_message_label.grid(row=3, column=0, sticky="w", pady=(10, 0))
        buttons = ttk.Frame(page)
        buttons.grid(row=4, column=0, sticky="ew", pady=(14, 0))
        buttons.columnconfigure(0, weight=1)
        ttk.Button(buttons, text="← Back", command=lambda: self.show("welcome")).grid(
            row=0, column=0, sticky="w")
        self.install_button = ttk.Button(buttons, text="Install", style="WizPrimary.TButton",
                                         command=self.start_install)
        self.install_button.grid(row=0, column=1, sticky="e")

    def _build_progress(self) -> None:
        tk, ttk = self.tk, self.ttk
        page = self.pages["progress"]
        page.columnconfigure(0, weight=1)
        ttk.Label(page, text="Installing Camera Restore", style="WizTitle.TLabel").grid(
            row=0, column=0, sticky="w")
        ttk.Label(page, text="The AI runtime and models are being downloaded automatically.\n"
                             "You can leave this window open while it works.",
                  style="WizSub.TLabel", justify="left").grid(row=1, column=0, sticky="w", pady=(4, 12))
        self.progress = ttk.Progressbar(page, mode="determinate", maximum=100.0)
        self.progress.grid(row=2, column=0, sticky="ew")
        self.progress_var = tk.StringVar(value="Starting…")
        ttk.Label(page, textvariable=self.progress_var, style="WizStatus.TLabel").grid(
            row=3, column=0, sticky="w", pady=(8, 8))
        log_wrap = ttk.Frame(page)
        log_wrap.grid(row=4, column=0, sticky="nsew")
        page.rowconfigure(4, weight=1)
        log_wrap.columnconfigure(0, weight=1)
        log_wrap.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_wrap, height=12, wrap="word", font=self.small_font,
                                borderwidth=1, highlightthickness=0)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        self.log_text.configure(state="disabled")
        bar = ttk.Scrollbar(log_wrap, orient="vertical", command=self.log_text.yview)
        bar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=bar.set)
        self.error_var = tk.StringVar(value="")
        self.error_label = ttk.Label(page, textvariable=self.error_var, style="WizError.TLabel",
                                     wraplength=760, justify="left")
        self.error_label.grid(row=5, column=0, sticky="w", pady=(8, 0))
        buttons = ttk.Frame(page)
        buttons.grid(row=6, column=0, sticky="ew", pady=(10, 0))
        buttons.columnconfigure(0, weight=1)
        self.cancel_button = ttk.Button(buttons, text="Cancel", command=self.cancel_install)
        self.cancel_button.grid(row=0, column=0, sticky="w")
        self.retry_button = ttk.Button(buttons, text="Try Again", style="WizPrimary.TButton",
                                       command=self.start_install)
        self.retry_button.grid(row=0, column=1, sticky="e")
        self.retry_button.grid_remove()

    def _build_done(self) -> None:
        tk, ttk = self.tk, self.ttk
        page = self.pages["done"]
        page.columnconfigure(0, weight=1)
        ttk.Label(page, text="You're all set", style="WizTitle.TLabel").grid(
            row=0, column=0, sticky="w")
        ttk.Label(page, text="Camera Restore is installed and its models are ready.",
                  style="WizSub.TLabel").grid(row=1, column=0, sticky="w", pady=(4, 14))
        box = ttk.LabelFrame(page, text="Summary", padding=(16, 12))
        box.grid(row=2, column=0, sticky="ew")
        box.columnconfigure(1, weight=1)
        self.done_rows: dict[str, object] = {}
        for row, (key, label) in enumerate([
            ("device", "Restoring with"),
            ("photos", "Restored photos folder"),
            ("models", "AI models folder"),
            ("launcher", "Launcher"),
        ]):
            ttk.Label(box, text=label + ":", style="WizSmall.TLabel").grid(
                row=row, column=0, sticky="nw", padx=(0, 12), pady=3)
            var = tk.StringVar(value="")
            self.done_rows[key] = var
            ttk.Label(box, textvariable=var, wraplength=560, justify="left").grid(
                row=row, column=1, sticky="w", pady=3)
        ttk.Label(page, text="Later, open Camera Restore from your Applications folder "
                             "(or the shortcut created for you).\nTo change folders, run setup again.",
                  style="WizSmall.TLabel", justify="left").grid(row=3, column=0, sticky="w", pady=(14, 0))
        buttons = ttk.Frame(page)
        buttons.grid(row=4, column=0, sticky="ew", pady=(20, 0))
        buttons.columnconfigure(0, weight=1)
        ttk.Button(buttons, text="Finish", command=self.on_close).grid(row=0, column=0, sticky="w")
        self.open_button = ttk.Button(buttons, text="Open Camera Restore", style="WizPrimary.TButton",
                                      command=self.open_app)
        self.open_button.grid(row=0, column=1, sticky="e")

    # ---- navigation and folder handling ----
    def show(self, name: str) -> None:
        self.pages[name].tkraise()

    def _browse(self, var, title: str) -> None:
        from tkinter import filedialog

        raw = var.get().strip()
        initial = Path(raw).expanduser() if raw else Path.home()
        while not initial.exists() and initial != initial.parent:
            initial = initial.parent
        chosen = filedialog.askdirectory(title="Choose " + title.lower(), initialdir=str(initial))
        if chosen:
            var.set(chosen)

    def _validate_and_save(self) -> bool:
        """Validate the three folder fields and save the config; returns True when valid."""
        raw = {
            "install_dir": self.install_dir_var.get(),
            "models_dir": self.models_dir_var.get(),
            "output_dir": self.output_dir_var.get(),
        }
        labels = {"install_dir": "App & runtime folder", "models_dir": "AI models folder",
                  "output_dir": "Restored photos folder"}
        resolved: dict[str, Path] = {}
        for key, text in raw.items():
            path, error = validate_folder(text, labels[key])
            if error:
                self._folder_message(error, error=True)
                return False
            resolved[key] = path
        need = space_needed_gb(self.summary, resolved["install_dir"], resolved["models_dir"])
        free_install = hardware.disk_free_gb(resolved["install_dir"])
        free_models = hardware.disk_free_gb(resolved["models_dir"])
        if same_filesystem(resolved["install_dir"], resolved["models_dir"]):
            if free_install < need:
                self._folder_message(
                    f"Not enough disk space: about {need:.1f} GB needed in "
                    f"{resolved['install_dir']} ({free_install:.1f} GB free).", error=True)
                return False
        else:
            runtime_need = runtime_space_gb(self.summary)
            if free_install < runtime_need:
                self._folder_message(
                    f"Not enough disk space in {resolved['install_dir']} "
                    f"({free_install:.1f} GB free; about {runtime_need:.1f} GB needed).", error=True)
                return False
            if free_models < MODEL_SPACE_GB:
                self._folder_message(
                    f"Not enough disk space in {resolved['models_dir']} "
                    f"({free_models:.1f} GB free; about {MODEL_SPACE_GB:.1f} GB needed).", error=True)
                return False
        cfg = {k: str(v) for k, v in resolved.items()}
        self.cfg = bootstrap.normalize_config(cfg, self.home)
        for key in ("install_dir", "models_dir", "output_dir"):
            getattr(self, key + "_var").set(self.cfg[key])
        try:
            paths.save_config(self.cfg, self.home)
        except OSError as exc:
            self._folder_message(f"Could not save your folder choices: {exc}", error=True)
            return False
        self._folder_message("", error=False)
        return True

    def _folder_message(self, message: str, error: bool = False) -> None:
        self.folder_message.set(message)
        self.folder_message_label.configure(
            style="WizError.TLabel" if error else "WizSmall.TLabel")

    # ---- install worker ----
    def start_install(self) -> None:
        if self.running:
            return
        if not self._validate_and_save():
            return
        self.show("progress")
        self.running = True
        self.cancelling = False
        self.result = None
        self.cancel_event.clear()
        self.progress.configure(value=0)
        self.progress_var.set("Starting…")
        self.error_var.set("")
        self.error_label.configure(style="WizError.TLabel")
        self.retry_button.grid_remove()
        self.cancel_button.configure(text="Cancel", command=self.cancel_install, state="normal")
        self._clear_log()
        cfg = dict(self.cfg)

        def work() -> None:
            try:
                result = bootstrap.run_setup(
                    cfg, self.home,
                    progress=lambda pct, msg: self.queue.put(("progress", pct, msg)),
                    log=lambda line: self.queue.put(("log", line)),
                    cancel=self.cancel_event.is_set,
                )
                self.queue.put(("done", result))
            except bootstrap.SetupCancelled:
                self.queue.put(("cancelled",))
            except Exception as exc:
                self.queue.put(("error", str(exc)))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def cancel_install(self) -> None:
        if not self.running:
            return
        self.cancelling = True
        self.cancel_event.set()
        self.cancel_button.configure(state="disabled")
        self.progress_var.set("Cancelling…")

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _append_log(self, line: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n")
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > 900:
            self.log_text.delete("1.0", f"{lines - 700}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _finish_install(self, result: dict) -> None:
        self.running = False
        self.cancelling = False
        self.result = result
        runtime = result.get("runtime", {})
        device = runtime.get("device") or self.summary["backend"]
        if runtime.get("cuda") == "True":
            device += f" · CUDA · torch {runtime.get('torch', '')}".rstrip(" ·")
        elif runtime.get("mps") == "True":
            device += f" · Metal/MPS · torch {runtime.get('torch', '')}".rstrip(" ·")
        else:
            device += f" · CPU · torch {runtime.get('torch', '')}".rstrip(" ·")
        cfg = result.get("config", self.cfg)
        self.done_rows["device"].set(device)
        self.done_rows["photos"].set(cfg.get("output_dir", ""))
        self.done_rows["models"].set(cfg.get("models_dir", ""))
        launcher = result.get("launcher") or "Installed"
        self.done_rows["launcher"].set(launcher)
        self.progress.configure(value=100)
        self.progress_var.set("Camera Restore is ready")
        self.show("done")

    def _install_failed(self, message: str) -> None:
        self.running = False
        self.cancelling = False
        self.progress_var.set("Setup stopped before finishing.")
        self.error_var.set(message or "Setup failed. Check the log above and try again.")
        self.cancel_button.configure(state="normal")
        self.cancel_button.configure(text="Back")
        self.cancel_button.configure(command=lambda: self._back_from_error())
        self.retry_button.grid()
        self.cancel_button.grid()

    def _back_from_error(self) -> None:
        self.cancel_button.configure(text="Cancel", command=self.cancel_install)
        self.retry_button.grid_remove()
        self.show("folders")

    def _cancelled(self) -> None:
        self.running = False
        self.cancelling = False
        self.cancel_button.configure(text="Cancel", command=self.cancel_install)
        self.retry_button.grid_remove()
        self._folder_message("Setup was cancelled. Click Install to try again.", error=False)
        self.show("folders")

    def _poll(self) -> None:
        try:
            while True:
                event = self.queue.get_nowait()
                kind = event[0]
                if kind == "progress":
                    self.progress.configure(value=max(0.0, min(100.0, event[1])))
                    self.progress_var.set(f"{int(event[1])}% · {event[2]}")
                elif kind == "log":
                    self._append_log(event[1])
                elif kind == "done":
                    self._finish_install(event[1])
                elif kind == "error":
                    self._install_failed(event[1])
                elif kind == "cancelled":
                    self._cancelled()
        except queue.Empty:
            pass
        if self._closing:
            if self.worker is None or not self.worker.is_alive():
                self.root.destroy()
                return
        self.root.after(80, self._poll)

    def open_app(self) -> None:
        from tkinter import messagebox

        try:
            bootstrap.launch_app(self.cfg if not self.result else self.result["config"], self.home)
        except Exception as exc:
            messagebox.showerror("Could not open Camera Restore", str(exc), parent=self.root)

    def on_close(self) -> None:
        from tkinter import messagebox

        if self.running and not self.cancelling:
            if not messagebox.askyesno("Quit setup",
                                       "Setup is still running. Stop and close it?",
                                       parent=self.root):
                return
            self.cancel_event.set()
            self.cancelling = True
            self._closing = True
            self.progress_var.set("Cancelling…")
            self.cancel_button.configure(state="disabled")
            return
        self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Camera Restore Setup could not open a window: {exc}", file=sys.stderr)
        return 1
    SetupWizard(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
