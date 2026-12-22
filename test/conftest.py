import pytest
from hexhamming import set_algo


@pytest.fixture(autouse=True)
def default_algorithm():
    """Undo ``set_algo``, which is process-wide, after every test.

    Otherwise one test that selects ``classic`` leaves all later tests and
    benchmarks running scalar code instead of what users get.
    """
    yield
    assert set_algo("auto") == ""
