import pytest

from twin import data


def _data_available() -> bool:
    return data.catalog_path().exists() and bool(list((data.data_dir() / "wave_split" / "chunks").glob("*.parquet")))


requires_data = pytest.mark.skipif(not _data_available(), reason="Twin-2K-500 data not found (set TWIN_DATA_DIR)")


@pytest.fixture(scope="session")
def persona_row():
    """First wave_split row (raw strings) — one persona for prompt/parse tests."""
    if not _data_available():
        pytest.skip("Twin-2K-500 data not found (set TWIN_DATA_DIR)")
    return next(data.iter_wave_split())


@pytest.fixture(scope="session")
def truth_frames():
    if not _data_available():
        pytest.skip("Twin-2K-500 data not found (set TWIN_DATA_DIR)")
    return data.load_wave13_responses(), data.load_wave4_responses()
