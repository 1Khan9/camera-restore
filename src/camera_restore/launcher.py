"""Top-level launcher used by the packaged app and setup executable."""

from __future__ import annotations

import sys

from . import __version__, paths


def _emit(line: str, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    if stream is not None:
        print(line, file=stream, flush=True)


def _diagnostics() -> int:
    from . import bootstrap, models

    _emit(f"Camera Restore {__version__}")
    _emit(f"frozen={getattr(sys, 'frozen', False)} executable={sys.executable}")
    _emit(f"bundle={bootstrap._bundle_roots()[:2]}")
    _emit(f"assets_dir={models.ASSETS_DIR} exists={models.ASSETS_DIR.is_dir()}")
    _emit(f"app_source={bootstrap.find_app_source()}")
    try:
        import tkinter

        _emit(f"tkinter={tkinter.TkVersion}")
    except Exception as exc:
        _emit(f"tkinter_error={exc}", error=True)
        return 1
    try:
        import certifi  # noqa: F401

        _emit("certifi=ok")
    except Exception as exc:
        _emit(f"certifi_error={exc}", error=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--diag":
        return _diagnostics()
    if args and args[0] in ("--version", "-V"):
        _emit(f"Camera Restore {__version__}")
        return 0
    if args and args[0] in ("--help", "-h"):
        print("Camera Restore — local photo detail restoration and clarity.\n\n"
              "  Camera Restore                 open the app (runs setup on first launch)\n"
              "  Camera Restore --wizard        change folders or run setup again\n"
              "  Camera Restore --headless ...  install without a window (see --help via Python)\n")
        return 0
    if args and args[0] == "--headless":
        from .bootstrap import headless_main

        return headless_main(args[1:])
    if "--wizard" in args or "--setup" in args:
        from . import wizard

        return wizard.main()
    cfg = paths.load_config()
    complete = paths.is_setup_complete(cfg)
    if complete:
        if getattr(sys, "frozen", False):
            from . import bootstrap

            try:
                bootstrap.launch_app(cfg)
            except Exception as exc:
                _show_error("Camera Restore could not start", str(exc))
                return 1
            return 0
        from . import app

        return app.main()
    if getattr(sys, "frozen", False) or sys.platform in ("darwin", "win32") or "DISPLAY" in __import__("os").environ:
        from . import wizard

        return wizard.main()
    from .bootstrap import headless_main

    return headless_main(args)


def _show_error(title: str, message: str) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, message, parent=root)
        root.destroy()
    except Exception:
        stream = sys.stderr
        if stream is not None:
            print(f"{title}: {message}", file=stream)


if __name__ == "__main__":
    raise SystemExit(main())
