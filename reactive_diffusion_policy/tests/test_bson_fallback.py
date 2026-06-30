import numpy as np


def test_bson_fallback_dumps_dicts_to_bytes():
    import bson

    payload = bson.dumps({"pose": np.asarray([1.0, 2.0, 3.0]), "name": "left"})

    assert isinstance(payload, bytes)
    assert b"pose" in payload
