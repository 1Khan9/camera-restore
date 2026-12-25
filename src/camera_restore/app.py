"""Tkinter desktop app for Camera Restore."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import __version__, hardware, models, paths

PHOTO_TYPES = ("*.jpg", "*.jpeg", "*.png", "*.heic", "*.heif", "*.tif", "*.tiff",
               "*.webp", "*.bmp")
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff",
                      ".webp", ".bmp"}


def open_folder(path: Path | str) -> None:
    """Open a folder in the system file browser."""
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif os.name == "nt":
        os.startfile(str(folder))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(folder)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def filter_photos(files: list[str]) -> list[Path]:
    """Keep existing supported photo files, preserving order and removing duplicates."""
    seen: set[str] = set()
    out: list[Path] = []
    for item in files:
        path = Path(item).expanduser()
        key = str(path.absolute())
        if key not in seen and path.suffix.lower() in SUPPORTED_SUFFIXES:
            seen.add(key)
            out.append(path)
    return out


class RestoreApp:
    """Main window controller."""

    def __init__(self, root, cfg: dict[str, str] | None = None) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.root = root
        self.cfg = dict(cfg or paths.load_config())
        self.models_dir = Path(self.cfg["models_dir"])
        self.output_dir = Path(self.cfg["output_dir"])
        self.photos: list[Path] = []
        self.device = None
        self.device_error: str | None = None
        self.device_checked = False
        self.busy = False
        self.queue: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.last_message = "Ready"

        root.title("Camera Restore")
        root.geometry("840x700")
        root.minsize(720, 620)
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
        heading_font = ("Helvetica Neue", 26, "bold") if sys.platform == "darwin" else ("Segoe UI", 22, "bold")
        sub_font = ("Helvetica Neue", 13) if sys.platform == "darwin" else ("Segoe UI", 11)
        small_font = ("Helvetica Neue", 11) if sys.platform == "darwin" else ("Segoe UI", 9)
        self.small_font = small_font
        style.configure("Title.TLabel", font=heading_font)
        style.configure("Subtitle.TLabel", font=sub_font)
        style.configure("Small.TLabel", font=small_font)
        style.configure("Status.TLabel", font=sub_font)
        style.configure("Primary.TButton", font=("Helvetica Neue", 14, "bold") if sys.platform == "darwin"
                        else ("Segoe UI", 11, "bold"))

        outer = ttk.Frame(root, padding=(22, 18, 22, 18))
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(3, weight=1)

        # Header
        header = ttk.Frame(outer)
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Camera Restore", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="Rebuild fine detail and clarity in your photos — locally and privately.",
                  style="Subtitle.TLabel").pack(anchor="w", pady=(2, 4))
        self.device_var = tk.StringVar(value="Checking graphics hardware…")
        self.device_label = ttk.Label(header, textvariable=self.device_var, style="Small.TLabel")
        self.device_label.pack(anchor="w")

        # Mode
        mode_frame = ttk.LabelFrame(outer, text="Mode", padding=(12, 8))
        mode_frame.grid(row=1, column=0, sticky="ew", pady=(14, 0))
        self.mode_var = tk.StringVar(value="clarity")
        clarity_row = ttk.Frame(mode_frame)
        clarity_row.pack(fill="x", anchor="w")
        ttk.Radiobutton(clarity_row, text="Camera Restore + Clarity  (recommended)",
                        variable=self.mode_var, value="clarity").pack(side="left")
        ttk.Label(mode_frame, text="Rebuilds fine detail, then blends only edge-coherent detail while "
                                  "smoothing grain in quiet areas.",
                  style="Small.TLabel").pack(anchor="w", padx=(22, 0))
        restore_row = ttk.Frame(mode_frame)
        restore_row.pack(fill="x", anchor="w", pady=(6, 0))
        ttk.Radiobutton(restore_row, text="Camera Restore",
                        variable=self.mode_var, value="restore").pack(side="left")
        ttk.Label(mode_frame, text="Rebuilds fine detail and keeps the original color and light.",
                  style="Small.TLabel").pack(anchor="w", padx=(22, 0))

        # Photos
        photos_frame = ttk.LabelFrame(outer, text="Photos", padding=(12, 8))
        photos_frame.grid(row=3, column=0, sticky="nsew", pady=(12, 0))
        toolbar = ttk.Frame(photos_frame)
        toolbar.pack(fill="x", pady=(0, 6))
        self.add_button = ttk.Button(toolbar, text="Add Photos…", command=self.add_photos)
        self.add_button.pack(side="left")
        self.remove_button = ttk.Button(toolbar, text="Remove Selected", command=self.remove_selected)
        self.remove_button.pack(side="left", padx=(8, 0))
        self.clear_button = ttk.Button(toolbar, text="Clear", command=self.clear_photos)
        self.clear_button.pack(side="left", padx=(8, 0))
        self.count_var = tk.StringVar(value="No photos added")
        ttk.Label(toolbar, textvariable=self.count_var, style="Small.TLabel").pack(side="right")

        list_wrap = ttk.Frame(photos_frame)
        list_wrap.pack(fill="both", expand=True)
        list_wrap.columnconfigure(0, weight=1)
        list_wrap.rowconfigure(0, weight=1)
        self.listbox = tk.Listbox(list_wrap, height=8, selectmode=tk.EXTENDED,
                                  activestyle="none", borderwidth=1, highlightthickness=0,
                                  font=small_font)
        self.listbox.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(list_wrap, orient="vertical", command=self.listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.listbox.configure(yscrollcommand=scrollbar.set)
        ttk.Label(photos_frame, text="HEIC, JPEG, PNG, TIFF, WebP and BMP are supported. "
                                     "Originals are never changed.",
                  style="Small.TLabel").pack(anchor="w", pady=(4, 0))

        # Output folder
        out_frame = ttk.LabelFrame(outer, text="Save restored photos to", padding=(12, 8))
        out_frame.grid(row=4, column=0, sticky="ew", pady=(12, 0))
        out_frame.columnconfigure(0, weight=1)
        self.output_var = tk.StringVar(value=str(self.output_dir))
        self.output_entry = ttk.Entry(out_frame, textvariable=self.output_var, state="readonly")
        self.output_entry.grid(row=0, column=0, sticky="ew")
        self.out_button = ttk.Button(out_frame, text="Choose Folder…", command=self.choose_output)
        self.out_button.grid(row=0, column=1, padx=(8, 0))

        # Progress + actions
        bottom = ttk.Frame(outer)
        bottom.grid(row=5, column=0, sticky="ew", pady=(14, 0))
        bottom.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(bottom, mode="determinate", maximum=100.0)
        self.progress.grid(row=0, column=0, columnspan=1, sticky="ew", pady=(0, 6))
        self.status_var = tk.StringVar(value="Ready")
        self.status_label = ttk.Label(bottom, textvariable=self.status_var, style="Status.TLabel")
        self.status_label.grid(row=1, column=0, sticky="w")
        actions = ttk.Frame(bottom)
        actions.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        actions.columnconfigure(0, weight=1)
        self.open_button = ttk.Button(actions, text="Open Output Folder",
                                      command=self.open_output_folder)
        self.open_button.grid(row=0, column=0, sticky="w")
        self.restore_button = ttk.Button(actions, text="Restore Photos", style="Primary.TButton",
                                         command=self.start_restore)
        self.restore_button.grid(row=0, column=1, sticky="e")
        self.restore_button.configure(state="disabled")

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(100, self._poll)
        root.after(150, self._start_device_check)

    # ---- device detection ----
    def _start_device_check(self) -> None:
        def work() -> None:
            try:
                device = hardware.select_device(preference="auto")
                self.queue.put(("device", device, None))
            except Exception as exc:
                self.queue.put(("device", None, str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def _set_device(self, device, error: str | None) -> None:
        self.device = device
        self.device_error = error
        self.device_checked = True
        if device is not None:
            self.device_var.set("This computer: " + device.describe())
        elif error:
            self.device_var.set("Graphics runtime not ready: " + error)
        self._refresh_controls()

    # ---- photo list ----
    def _refresh_controls(self) -> None:
        state = "disabled" if self.busy else "normal"
        for widget in (self.add_button, self.remove_button, self.clear_button, self.out_button):
            widget.configure(state=state)
        ready = self.device_checked and self.device is not None and bool(self.photos) and not self.busy
        self.restore_button.configure(state="normal" if ready else "disabled")

    def _refresh_photo_count(self) -> None:
        count = len(self.photos)
        self.count_var.set("No photos added" if count == 0 else
                           ("1 photo" if count == 1 else f"{count} photos"))
        self._refresh_controls()

    def add_photos(self) -> None:
        from tkinter import filedialog

        chosen = filedialog.askopenfilenames(
            title="Choose photos to restore",
            filetypes=[("Photos", " ".join(PHOTO_TYPES)), ("All files", "*")],
        )
        added = filter_photos(list(chosen))
        known = {str(p.absolute()) for p in self.photos}
        for path in added:
            key = str(path.absolute())
            if key in known:
                continue
            known.add(key)
            self.photos.append(path)
            self.listbox.insert("end", str(path))
        self._refresh_photo_count()

    def remove_selected(self) -> None:
        for index in reversed(self.listbox.curselection()):
            self.listbox.delete(index)
            del self.photos[index]
        self._refresh_photo_count()

    def clear_photos(self) -> None:
        self.listbox.delete(0, "end")
        self.photos.clear()
        self._refresh_photo_count()

    def choose_output(self) -> None:
        from tkinter import filedialog

        initial = self.output_dir if self.output_dir.exists() else self.output_dir.parent
        chosen = filedialog.askdirectory(title="Choose folder for restored photos",
                                         initialdir=str(initial))
        if not chosen:
            return
        folder = Path(chosen).expanduser().absolute()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._error("Folder unavailable", f"Could not create that folder:\n{exc}")
            return
        self.output_dir = folder
        self.output_var.set(str(folder))
        self.cfg["output_dir"] = str(folder)
        try:
            paths.save_config(self.cfg)
        except OSError:
            pass

    def open_output_folder(self) -> None:
        try:
            open_folder(self.output_dir)
        except Exception as exc:
            self._error("Could not open folder", str(exc))

    # ---- restoring ----
    def start_restore(self) -> None:
        if self.busy or not self.photos or self.device is None:
            return
        if not models.models_ready(self.models_dir):
            self._error(
                "Models are not downloaded yet",
                "Camera Restore Setup has not finished downloading the AI models.\n"
                "Run Camera Restore Setup again to finish the download.",
            )
            return
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._error("Folder unavailable", f"Could not create the output folder:\n{exc}")
            return
        self.busy = True
        self.last_message = ""
        self.progress.configure(value=0)
        self.status_var.set("Starting…")
        mode = self.mode_var.get()
        photos = list(self.photos)
        out_dir = self.output_dir
        device = self.device

        def work() -> None:
            from . import engine

            results: list[dict] = []
            errors: list[tuple[str, str]] = []
            started = time.monotonic()
            total = len(photos)
            for index, photo in enumerate(photos):
                def on_progress(percent: int, message: str, idx: int = index) -> None:
                    overall = (idx + percent / 100.0) / total * 100.0
                    self.queue.put(("progress", overall, f"{photo.name} — {message}"))

                try:
                    info = engine.process_file(
                        photo, mode=mode, models_dir=self.models_dir,
                        output_dir=out_dir, device=device, progress=on_progress,
                    )
                    results.append(info)
                except Exception as exc:
                    errors.append((str(photo), str(exc)))
                    self.queue.put(("progress", (index + 1) / total * 100.0,
                                    f"Skipped {photo.name}: {exc}"))
            self.queue.put(("done", results, errors, round(time.monotonic() - started, 1)))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        self._refresh_controls()

    def _finish(self, results: list[dict], errors: list[tuple[str, str]], seconds: float) -> None:
        self.busy = False
        if not errors:
            self.progress.configure(value=100)
        ok = len(results)
        if ok and not errors:
            self.last_message = f"Restored {ok} photo{'s' if ok != 1 else ''} in {seconds:.0f}s — saved to {self.output_dir}"
            self.status_var.set(self.last_message)
        elif ok and errors:
            self.last_message = f"Restored {ok} photo{'s' if ok != 1 else ''}; {len(errors)} failed — saved to {self.output_dir}"
            self.status_var.set(self.last_message)
            details = "\n".join(f"• {Path(path).name}: {reason}" for path, reason in errors[:8])
            self._error("Some photos could not be restored", details)
        elif errors:
            self.status_var.set(f"Could not restore {len(errors)} photo{'s' if len(errors) != 1 else ''}.")
            details = "\n".join(f"• {Path(path).name}: {reason}" for path, reason in errors[:8])
            self._error("Restore failed", details)
        self._refresh_controls()

    # ---- queue polling / closing ----
    def _poll(self) -> None:
        try:
            while True:
                event = self.queue.get_nowait()
                kind = event[0]
                if kind == "device":
                    self._set_device(event[1], event[2])
                elif kind == "progress":
                    self.progress.configure(value=max(0.0, min(100.0, event[1])))
                    self.status_var.set(event[2])
                elif kind == "done":
                    self._finish(event[1], event[2], event[3])
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _error(self, title: str, message: str) -> None:
        from tkinter import messagebox

        messagebox.showerror(title, message, parent=self.root)

    def on_close(self) -> None:
        from tkinter import messagebox

        if self.busy:
            if not messagebox.askyesno(
                "Quit Camera Restore",
                "Photos are still being restored. Quit after the current step?",
                parent=self.root,
            ):
                return
        self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Camera Restore could not open a window: {exc}", file=sys.stderr)
        return 1
    RestoreApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
