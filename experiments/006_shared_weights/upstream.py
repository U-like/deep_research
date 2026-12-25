"""Re-use the published training, stream and evaluation code from experiment 005."""
from pathlib import Path
import sys
OLD = Path(__file__).resolve().parents[1] / "005_compressible"
sys.path.insert(0, str(OLD))
from learner import (np, F, BASE, EXTRA, LIMIT, RESERVE, STARTS, jobs, make_data,
                     build, Local, ingest, load, snapshot, norm, tags, error,
                     test_basis, ProcessPoolExecutor, read, writerows, P)
from packing import (pack, restore, directory, parameters, adaptive, HEADER, NAMES,
                     ARCH, CORE, decode, split, join)
from states import fields
