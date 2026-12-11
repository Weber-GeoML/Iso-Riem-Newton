"""Fetch the pinned public Iso-Riem-Opt model and official MNIST inputs."""

from __future__ import annotations

import errno
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from irn_sources import activate_legacy


_UPSTREAM_URL = "https://github.com/Weber-GeoML/Iso-Riem-Opt.git"
_CHECKOUT_ROOT = Path(__file__).resolve().parents[4]
_RAW_IDX = {
    "train-images-idx3-ubyte": (
        47_040_016, "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    ),
    "train-labels-idx1-ubyte": (
        60_008, "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
    ),
    "t10k-images-idx3-ubyte": (
        7_840_016, "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    ),
    "t10k-labels-idx1-ubyte": (
        10_008, "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
    ),
}


def _verify_checkout(checkout: Path, provenance) -> None:
    git_dir = checkout / ".git"
    head = git_dir / "HEAD"
    if checkout.is_symlink() or git_dir.is_symlink() or not git_dir.is_dir() or head.is_symlink():
        raise ValueError("Expected a standalone cached Git checkout.")
    if head.read_text(encoding="utf-8").strip() != provenance.PINNED_UPSTREAM_COMMIT:
        raise ValueError("The cached checkout must be detached at the pinned upstream commit.")

    def verified_file(relative_path: str) -> Path:
        candidate = checkout / relative_path
        if not candidate.is_file() or not candidate.resolve().is_relative_to(checkout):
            raise ValueError(f"Missing or external upstream file {relative_path}.")
        return candidate

    for relative_path in provenance.CRITICAL_UPSTREAM_FILES:
        verified_file(relative_path)
    provenance.capture_upstream_provenance(checkout)
    for name, (expected_size, expected_digest) in _RAW_IDX.items():
        path = verified_file(f"data/MNIST/raw/{name}")
        if path.stat().st_size != expected_size or provenance.sha256_file(path) != expected_digest:
            raise ValueError(f"The official MNIST IDX file differs from the pinned bytes: {name}.")


def _fetch_checkout(checkout: Path, commit: str) -> None:
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required to download the public Iso-Riem-Opt checkout.")
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    env.update(
        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
        NETRC=os.devnull, TMPDIR=str(checkout.parent),
    )
    git_command = [
        git, "-c", "credential.helper=", "-c", "credential.interactive=false",
        "-c", "http.extraHeader=", "-c", "http.followRedirects=false",
        "-c", f"core.hooksPath={os.devnull}",
    ]
    commands = (
        ("init", "--quiet", "--template="),
        ("fetch", "--quiet", "--depth=1", "--no-tags", "--no-recurse-submodules", _UPSTREAM_URL, commit),
        ("checkout", "--quiet", "--detach", "FETCH_HEAD"),
    )
    for args in commands:
        try:
            subprocess.run(
                [*git_command, *args], cwd=checkout, env=env, check=True, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180,
            )
        except subprocess.CalledProcessError as exc:
            error = exc.stderr.strip() or f"exit status {exc.returncode}"
            raise RuntimeError(f"Public Iso-Riem-Opt git {args[0]} failed: {error}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Public Iso-Riem-Opt git {args[0]} timed out.") from exc


def get_public_upstream(cache_root: Path | None = None) -> Path:
    """Return a verified checkout whose data directory is ``checkout / "data"``.

    Use the given cache directory, ``IRN_PUBLIC_ASSET_CACHE``, or the default
    under the user's home directory. A failed fetch leaves no published entry.
    """
    activate_legacy("mnist")
    from irn_experiments.mnist import provenance

    if cache_root is None:
        override = os.environ.get("IRN_PUBLIC_ASSET_CACHE")
        cache_root = Path(override) if override else Path.home() / ".cache" / "iso-riem-newton"
    cache = cache_root.expanduser().resolve()
    if cache.is_relative_to(_CHECKOUT_ROOT):
        raise ValueError("Choose a public asset cache directory outside the IRN checkout.")
    checkout = cache / f"Iso-Riem-Opt-{provenance.PINNED_UPSTREAM_COMMIT}"
    if checkout.exists() or checkout.is_symlink():
        try:
            _verify_checkout(checkout, provenance)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"The public asset cache at {checkout} is invalid. Move it aside and retry: {exc}") from exc
        return checkout

    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".iso-riem-opt-", dir=cache) as temporary:
        candidate = Path(temporary) / "checkout"
        candidate.mkdir()
        _fetch_checkout(candidate, provenance.PINNED_UPSTREAM_COMMIT)
        _verify_checkout(candidate, provenance)
        try:
            candidate.rename(checkout)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise
            # Another reader may have published a verified checkout first.
            _verify_checkout(checkout, provenance)
    return checkout
