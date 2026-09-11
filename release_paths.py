"""Portable locations for separately obtained TuneTables code and weights."""
import importlib.util
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def tunetables_package():
    override = os.environ.get("TUNETABLES_PACKAGE")
    if override:
        return Path(override).expanduser().resolve()
    spec = importlib.util.find_spec("tunetables")
    if spec and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    return ROOT / "external/TuneTables/tunetables"

def tunetables_checkpoint():
    return Path(os.environ.get("TUNETABLES_CHECKPOINT", str(ROOT / "results/review_revision/assets/prior_diff_real_checkpoint_n_0_epoch_42.cpkt"))).expanduser()
