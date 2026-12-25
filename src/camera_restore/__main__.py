"""Allow ``python -m camera_restore`` to launch setup or the app."""

from .launcher import main

if __name__ == "__main__":
    raise SystemExit(main())
