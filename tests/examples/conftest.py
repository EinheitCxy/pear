import pytest


@pytest.fixture(scope="session")
def high_bay_model():
    """Keep the full aisle, with room for the elbow above the middle shelf."""
    from examples.hei_rebot.scenes.retail import build

    return build("supermarket", mobile=True, retail_pet=True, seed=0, upper_z=1.20)
