"""Bundles the native sources into wheels; all project metadata is in pyproject.toml."""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NATIVE_PATTERNS = ("*.hpp", "*.cpp", "*.cu")


def collect_native_sources(repo_root: Path) -> tuple[Path, ...]:
    """Every native source, then the root CMakeLists.txt."""
    native = repo_root / "native"
    sources = [path for pattern in NATIVE_PATTERNS for path in sorted(native.glob(pattern))]
    if not sources:
        raise FileNotFoundError(f"no native sources in {native}")
    return (*sources, repo_root / "CMakeLists.txt")


def copy_native_sources(repo_root: Path, dest_dir: Path) -> list[str]:
    """Copy the sources flat into dest_dir and return the new paths."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    return [str(shutil.copy2(path, dest_dir / path.name)) for path in collect_native_sources(repo_root)]


def make_build_py_class(base_cmd: type) -> type:
    """Extend a build_py command; a parameter, so that loading this file needs no setuptools."""

    class BuildPyWithNative(base_cmd):
        def _native_dest(self) -> Path:
            return Path(self.build_lib) / "orca5_graphlets" / "_native"

        def run(self) -> None:
            super().run()
            copy_native_sources(ROOT, self._native_dest())

        def get_outputs(self, include_bytecode=1) -> list[str]:
            copied = [str(self._native_dest() / path.name) for path in collect_native_sources(ROOT)]
            return [*super().get_outputs(include_bytecode), *copied]

    return BuildPyWithNative


if __name__ == "__main__":
    from setuptools import setup
    from setuptools.command.build_py import build_py

    BuildPyWithNative = make_build_py_class(build_py)
    setup(cmdclass={"build_py": BuildPyWithNative})
