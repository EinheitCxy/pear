import pytest


@pytest.fixture(scope="session")
def high_bay_model():
    """Keep the full aisle, with room for the elbow above the middle shelf."""
    from examples.hei_rebot.scenes.retail import build

    return build("supermarket", mobile=True, retail_pet=True, seed=0, upper_z=1.20)


@pytest.fixture
def sku_packages(tmp_path, monkeypatch):
    """Synthetic label IDs keep the private inventory out of tests and the public repository."""
    from examples.hei_rebot.perception import sku

    (tmp_path / "sku_packages.csv").write_text(
        "sku_id,sku_name,variant,asset_sku\n"
        "900001,芬达零卡橙味瓶装500毫升,Fanta Zero Orange,REN2304-00381\n"
        "900002,常规包装芬达零卡橙味塑料瓶500ml,Fanta Zero Orange,REN2304-00381\n"
        "900003,可口可乐零度瓶装500毫升,Coca-Cola Zero Cola,\n"
        "900004,可口可乐瓶装600毫升,Coca-Cola Regular Cola,\n"
        "900005,芬达橙味塑料瓶1500毫升,Fanta Orange,REN2304-00368\n"
        "900006,芬达橙味零卡塑料瓶1000ml,Fanta Zero Orange,REN2304-00382\n"
        "900007,芬达橙味瓶装1000毫升,Fanta Orange,REN2304-00422\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sku, "CONFIGS", tmp_path)
    sku._packages.cache_clear()
    yield
    sku._packages.cache_clear()
