import pytest
from tracemark.infrastructure.storage.local import LocalObjectStore


def test_local_store_roundtrip_and_path_traversal(tmp_path):
    store = LocalObjectStore(tmp_path)
    store.put("tenant-a/audio/test.bin", b"abc")
    assert store.get("tenant-a/audio/test.bin") == b"abc"
    with pytest.raises(ValueError):
        store.put("../escape.bin", b"no")
