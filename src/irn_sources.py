"""Import preserved solver variants from their physical functional directories."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

SOURCE_ROOT = Path(__file__).resolve().parent
with (SOURCE_ROOT / "source-layout.json").open(encoding="utf-8") as stream:
    _FILES = json.load(stream)

_NAMES = {
    "banana": "irn_banana",
    "river_r1_r4": "irn_river_r1_r4",
    "river_r5": "irn_river_r5",
    # Historical MNIST tensor records serialize class paths under this name.
    "mnist": "irn_experiments",
}


def source_file(variant, logical_path):
    """Resolve a source name retained in the original run manifests."""
    relative = Path(logical_path).as_posix()
    actual = (SOURCE_ROOT / _FILES[variant][relative]).resolve(strict=True)
    if not actual.is_relative_to(SOURCE_ROOT) or not actual.is_file():
        raise ImportError(f"Invalid {variant} source: {relative}")
    return actual


def _package(name, variant, directory):
    init = source_file(variant, f"{directory}/__init__.py")
    locations = sorted({
        str(source_file(variant, logical).parent)
        for logical in _FILES[variant]
        if Path(logical).parent.as_posix() == directory
    })
    if name in sys.modules:
        current = sys.modules[name]
        if getattr(current, "__file__", None) != str(init) or list(getattr(current, "__path__", ())) != locations:
            raise ImportError(f"{name} is already loaded from another checkout. Restart the notebook kernel.")
        return current

    spec = spec_from_file_location(name, init, submodule_search_locations=locations)
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]
        raise
    return module


def load(variant):
    """Return the published implementation package for a named experiment variant."""
    name = _NAMES[variant]
    result = _package(name, variant, "irn_experiments")
    if variant == "mnist":
        result.mnist = _package(f"{name}.mnist", variant, "irn_experiments/mnist")
    return result


def activate_legacy(variant):
    """Use the canonical package name found in the original MNIST tensor archive."""
    if variant != "mnist":
        raise ValueError("Only MNIST requires the historical module name.")
    return load(variant)
