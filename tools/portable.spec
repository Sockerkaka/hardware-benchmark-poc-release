# One Analysis and PYZ; both launchers share the collected native/runtime dependencies.
import os
from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata

repo = Path(SPECPATH).parent
info = Path(DISTPATH) / "build-info.json"
metadata = copy_metadata("scikit-learn", recursive=True) + copy_metadata("psutil")
cnn_enabled = os.environ.get("HARDWARE_BENCHMARK_CNN_BUILD") == "1"
if cnn_enabled:
    metadata += copy_metadata("torch", recursive=True)
a = Analysis(
    [str(repo / "tools/portable_entry.py")],
    pathex=[str(repo / "src")],
    binaries=[],
    datas=[(str(info), "hardware_benchmark"), *metadata],
    hiddenimports=["sklearn.ensemble", "threadpoolctl"] + (["torch"] if cnn_enabled else []),
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
gui = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="HardwareBenchmark",
    console=False, debug=False, strip=False, upx=False,
)
cli = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="HardwareBenchmarkCLI",
    console=True, debug=False, strip=False, upx=False,
)
app = COLLECT(
    gui, cli, a.binaries, a.datas, strip=False, upx=False, name="HardwareBenchmark",
)
