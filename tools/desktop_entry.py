"""PyInstaller entry: no dependency on the working directory or an installed source tree."""

from hardware_benchmark.desktop.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
