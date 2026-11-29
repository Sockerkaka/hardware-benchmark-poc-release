"""Common PyInstaller entry for the windowed and console executables."""

from hardware_benchmark.portable import main

if __name__ == "__main__":
    raise SystemExit(main())
