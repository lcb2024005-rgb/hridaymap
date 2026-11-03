import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def synthetic_case():
    from hridaymap.phantom.synthetic_ct import generate
    return generate(seed=0, gap=True)
