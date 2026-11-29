"""Build a portable Windows folder and ZIP. Developer command, not user installation."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True, help="New build directory")
    parser.add_argument(
        "--cnn",
        action="store_true",
        help="Include the separately qualified optional CPU CNN runtime",
    )
    options = parser.parse_args()
    output: Path = options.output.resolve()
    repo = Path(__file__).resolve().parents[1]
    if sys.platform != "win32":
        parser.error("The current portable build target is Windows")
    output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    info = {
        "revision": revision,
        "built_at": datetime.now(UTC).isoformat(),
        "source_hashes": {
            p.relative_to(repo / "src").as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((repo / "src/hardware_benchmark").rglob("*.py"))
        },
        "build_tool": version("pyinstaller"),
    }
    info["cnn_enabled"] = options.cnn
    info["launcher_strategy"] = "shared-analysis-dual-exe-v1"
    info["packaging_hashes"] = {
        name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
        for name in ("tools/portable.spec", "tools/portable_entry.py", "tools/build_desktop.py")
    }
    source_info = output / "build-info.json"
    source_info.write_text(json.dumps(info, indent=2), encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--distpath",
        str(output),
        "--workpath",
        str(output / "build"),
        str(repo / "tools/portable.spec"),
    ]
    with (output / "build.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=repo,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env={**os.environ, "HARDWARE_BENCHMARK_CNN_BUILD": "1" if options.cnn else "0"},
        )
    app = output / "HardwareBenchmark"
    shutil.copyfile(repo / "docs/DESKTOP_QUICKSTART.txt", app / "START HERE.txt")
    shutil.copyfile(source_info, app / "build-info.json")
    shutil.copyfile(repo / "command_list.md", app / "COMMANDS.md")
    with (app / "dependencies.txt").open("w", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    # Retain license notices alongside the bundled distributions.
    notices = app / "THIRD_PARTY_LICENSES"
    notices.mkdir()
    from importlib.metadata import distribution

    packages = (
        "numpy",
        "scipy",
        "scikit-learn",
        "psutil",
        "joblib",
        "threadpoolctl",
        "narwhals",
        "cloudpickle",
        "pyinstaller",
    )
    if options.cnn:
        packages += (
            "torch",
            "filelock",
            "fsspec",
            "jinja2",
            "markupsafe",
            "mpmath",
            "networkx",
            "sympy",
            "typing_extensions",
        )
    for package in packages:
        dist = distribution(package)
        for item in dist.files or []:
            if "license" in str(item).lower() or "copying" in str(item).lower():
                source = Path(dist.locate_file(item))
                if source.is_file():
                    target = notices / package / str(item)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
    archive = Path(
        shutil.make_archive(
            str(output / "HardwareBenchmark-Windows-x64"),
            "zip",
            root_dir=output,
            base_dir="HardwareBenchmark",
        )
    )
    (output / "SHA256.txt").write_text(
        hashlib.sha256(archive.read_bytes()).hexdigest() + "  " + archive.name + "\n",
        encoding="ascii",
    )
    print(f"Portable application: {app / 'HardwareBenchmark.exe'}")
    print(f"Console: {app / 'HardwareBenchmarkCLI.exe'}")
    print(f"Archive: {archive}")


if __name__ == "__main__":
    main()
