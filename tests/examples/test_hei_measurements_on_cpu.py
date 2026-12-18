import json

import pytest


def test_sku_measurement_to_contact(tmp_path):
    from examples.hei_rebot.scenes.measurements import load_products

    src = tmp_path / "measurements.json"
    record = dict(
        mass_g=[512, 513, 515],
        profile_mm=[[0, 55], [100, 64], [225, 30]],
        shelf_pull_n=[[1, 2], [2, 4], [3, 6]],
        pad_pull_n=[[3, 4], [5, 5], [10, 10]],
    )
    src.write_text(json.dumps({"cola": record}))
    sku = load_products(src)["cola"]
    assert (sku.height, sku.radius, sku.mass) == pytest.approx((0.225, 0.032, 0.513))
    assert sku.profile[-1] == pytest.approx((1, 30 / 64))
    assert sku.friction == 0.5 and sku.pad_friction == 1
    for patch in (
        dict(mass_g=[1, 2]),
        dict(profile_mm=[[0, 40], [0, 60], [220, 30]]),
        dict(pad_pull_n=[[3, 0]] * 3),
        dict(mass_g=[512, float("nan"), 512]),
        dict(unknown=True),
    ):
        src.write_text(json.dumps({"cola": {**record, **patch}}))
        with pytest.raises(ValueError):
            load_products(src)
