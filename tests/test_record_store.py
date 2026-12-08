"""The compressed record store behind edge attributes and node properties."""

import pickle
import threading

import numpy as np
import pytest

from gandalf.edge_id_store import NodeIdStore
from gandalf.record_store import RecordSpool, RecordStore


def _records(count, missing=()):
    """Records that share most of their bytes, as one kind of record does."""
    return [
        (
            None
            if i in missing
            else b'{"attribute_type_id":"biolink:publications","value":["PMID:%d"]}' % i
        )
        for i in range(count)
    ]


def _build(directory, records, stem="things"):
    return RecordStore.build(directory, stem, len(records), records.__getitem__)


def test_round_trip_without_a_dictionary(tmp_path):
    records = _records(50)
    with _build(tmp_path, records) as store:
        assert len(store) == 50
        assert [store.get(i) for i in range(50)] == records
    # too few records to train on: the dictionary file is there and empty
    assert (tmp_path / "things.dict").read_bytes() == b""
    assert RecordStore.exists(tmp_path, "things")
    assert not RecordStore.exists(tmp_path, "others")


def test_round_trip_with_a_trained_dictionary(tmp_path):
    records = _records(30_000, missing={0, 7, 29_999})
    with _build(tmp_path, records) as store:
        assert (tmp_path / "things.dict").stat().st_size > 0
        assert store.get_many(range(len(records))) == records
        raw = sum(len(r) for r in records if r)
        assert (tmp_path / "things.bin").stat().st_size < raw / 2
    with RecordStore.load(tmp_path, "things") as reopened:
        assert reopened.get(12_345) == records[12_345]


def test_indices_without_a_record(tmp_path):
    records = _records(20, missing={0, 3, 4, 19})
    with _build(tmp_path, records) as store:
        assert store.get(3) is None
        assert store.get(-1) is None and store.get(20) is None
        assert store.get_many([19, 5, 5, 99, -2, 0]) == [
            None,
            records[5],
            records[5],
            None,
            None,
            None,
        ]
        assert store.get_many(np.array([2, 1])) == [records[2], records[1]]
        assert store.get_many([]) == []
        assert list(store.items()) == [
            (i, r) for i, r in enumerate(records) if r is not None
        ]


def test_store_with_no_records(tmp_path):
    with _build(tmp_path, [None, None, None]) as store:
        assert len(store) == 3
        assert store.get(1) is None
        assert list(store.items()) == []
    with _build(tmp_path, [], stem="empty") as store:
        assert len(store) == 0 and store.get_many([0]) == [None]


@pytest.mark.parametrize("in_memory", [False, True])
def test_load_mapped_or_in_memory(tmp_path, in_memory):
    records = _records(200, missing={5})
    _build(tmp_path, records).close()
    with RecordStore.load(tmp_path, "things", in_memory=in_memory) as store:
        assert store.get_many(range(200)) == records
        assert store.nbytes() > 0


def test_offsets_are_as_narrow_as_the_blob_allows(tmp_path):
    with _build(tmp_path, _records(10)) as store:
        assert store.offsets.dtype == np.uint32
        assert len(store.offsets) == 11


def test_rebuilding_replaces_the_store(tmp_path):
    _build(tmp_path, _records(10)).close()
    records = [b"other-%d" % i for i in range(4)]
    with _build(tmp_path, records) as store:
        assert store.get_many(range(4)) == records
    assert not list(tmp_path.glob("*.tmp"))


def test_reads_from_several_threads(tmp_path):
    records = _records(30_000)
    failures = []
    with _build(tmp_path, records) as store:

        def read(offset):
            for i in range(offset, len(records), 97):
                if store.get(i) != records[i]:
                    failures.append(i)

        threads = [threading.Thread(target=read, args=(n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert not failures


def test_spool_reads_back_by_index(tmp_path):
    path = tmp_path / "spool.tmp"
    spool = RecordSpool(path, 5)
    spool.add(1, b"one")
    spool.add(4, b"four")
    with pytest.raises(ValueError):
        spool.add(4, b"again")
    spool.finish()
    assert spool.records == 2
    assert [spool.get(i) for i in range(5)] == [None, b"one", None, None, b"four"]
    spool.close()
    assert not path.exists()


def test_empty_spool(tmp_path):
    spool = RecordSpool(tmp_path / "spool.tmp", 2)
    spool.finish()
    assert spool.get(0) is None and spool.records == 0
    spool.close()


# ---------------------------------------------------------------------------
# Node ID -> index, searched in the stored IDs
# ---------------------------------------------------------------------------

AWKWARD_IDS = ['A:"quoted"', "A:back\\slash", "A:tab\there", "A:ünï", "A:1", "A:10"]


@pytest.mark.parametrize("in_memory", [False, True])
@pytest.mark.parametrize(
    "ids",
    [
        sorted(f"CURIE:{i}" for i in range(300)),
        [f"CURIE:{(i * 7) % 300}" for i in range(300)],
        AWKWARD_IDS,
    ],
    ids=["sorted", "shuffled", "escaped"],
)
def test_node_ids_look_up_after_save_and_load(tmp_path, ids, in_memory):
    built = NodeIdStore.from_ids(ids)
    built.save(tmp_path)
    metadata = pickle.loads(pickle.dumps(built.metadata()))
    assert (tmp_path / NodeIdStore.order_file).exists() == (built.order is not None)

    store = NodeIdStore.load(tmp_path, metadata, in_memory=in_memory)
    for idx, node_id in enumerate(ids):
        assert store.index_of(node_id) == idx
        assert store.get(idx) == node_id
    for absent in ("", "A", "CURIE", "CURIE:300", "ZZZ:1", None):
        assert store.index_of(absent) is None
    store.close()


def test_saving_sorted_ids_removes_a_stale_order_file(tmp_path):
    NodeIdStore.from_ids(["B:1", "A:1"]).save(tmp_path)
    assert (tmp_path / NodeIdStore.order_file).exists()
    NodeIdStore.from_ids(["A:1", "B:1"]).save(tmp_path)
    assert not (tmp_path / NodeIdStore.order_file).exists()
