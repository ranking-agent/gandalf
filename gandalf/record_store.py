"""Records by index, each compressed on its own, in one memory-mapped blob.

Edge attributes, per-edge source URLs and node properties are read a record
at a time, for the edges and nodes of one response, and are most of a graph
on disk.  They are stored as three files per store (``<stem>`` is the
store's name):

- ``<stem>.bin``: each record as one zstd frame, back to back in index
  order.  An index with no record has an empty span.
- ``<stem>_offsets.npy``: ``count + 1`` offsets; record *i* is
  ``blob[offsets[i]:offsets[i + 1]]``.  ``uint32`` while the blob fits,
  ``int64`` beyond.
- ``<stem>.dict``: the zstd dictionary every frame was compressed with,
  trained on a sample of the records; empty when there were too few to
  train one.

Records of one kind share their keys and most of their structure, so a
dictionary does the work a larger compression window would: on the
Translator graph edge attributes take about a quarter of their JSON, and a
record still decompresses alone in under a microsecond.

The blob is memory-mapped, so every process that opens a graph shares one
copy of it in the page cache; only the records a query reads are
decompressed, into that query's own memory.
"""

import mmap
import threading
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Tuple, Union

import numpy as np
import zstandard

#: zstd level for the records.  Decompression costs the same at any level
#: and a graph is built once, so this buys size with build time.
COMPRESSION_LEVEL = 19

#: Size of the trained dictionary (zstd's own default).
DICTIONARY_BYTES = 112 * 1024

#: Records sampled, evenly through the store, to train the dictionary.
_DICTIONARY_SAMPLES = 100_000

#: Train a dictionary only on at least this many bytes of samples: below
#: it the dictionary would be larger than what it saves.
_MIN_TRAINING_BYTES = 8 * DICTIONARY_BYTES

#: Records compressed per call when the build runs them on several threads.
_BATCH = 20_000

_UINT32_MAX = np.iinfo(np.uint32).max

Blob = Union[bytes, mmap.mmap]

#: Returns the record at an index, or None (or ``b""``) if it has none.
GetRecord = Callable[[int], Optional[bytes]]


def train_dictionary(samples: List[bytes]) -> bytes:
    """A dictionary for records like *samples*, or ``b""`` for too few.

    >>> train_dictionary([b"x"] * 10)
    b''
    """
    samples = [s for s in samples if s]
    if sum(map(len, samples)) < _MIN_TRAINING_BYTES:
        return b""
    try:
        trained: bytes = zstandard.train_dictionary(
            DICTIONARY_BYTES, list(samples)
        ).as_bytes()
    except zstandard.ZstdError:
        # Samples too alike (or too few) for the trainer to find anything.
        return b""
    return trained


def _compressor(dictionary: bytes, level: int) -> zstandard.ZstdCompressor:
    if dictionary:
        return zstandard.ZstdCompressor(
            level=level, dict_data=zstandard.ZstdCompressionDict(dictionary)
        )
    return zstandard.ZstdCompressor(level=level)


def _compress_all(
    compressor: zstandard.ZstdCompressor, records: List[bytes]
) -> List[bytes]:
    """Compress each of *records* as its own frame, on every core if the
    zstandard build can (its C backend; the CFFI one compresses in turn)."""
    multi = getattr(compressor, "multi_compress_to_buffer", None)
    if multi is not None and len(records) > 1:
        try:
            return [segment.tobytes() for segment in multi(records, threads=-1)]
        except NotImplementedError:
            pass
    return [compressor.compress(record) for record in records]


class RecordStore:
    """Compressed records by index (see the module docstring).

    Examples:
        >>> import tempfile
        >>> records = [b"alpha", None, b"gamma"]
        >>> with tempfile.TemporaryDirectory() as d:
        ...     with RecordStore.build(d, "demo", 3, records.__getitem__) as store:
        ...         (len(store), store.get(0), store.get(1),
        ...          store.get_many([2, 1, 9]), list(store.items()))
        (3, b'alpha', None, [b'gamma', None, None], [(0, b'alpha'), (2, b'gamma')])
    """

    def __init__(self, blob: Blob, offsets: np.ndarray, dictionary: bytes):
        self._blob = blob
        self.offsets = offsets
        self._dictionary = (
            zstandard.ZstdCompressionDict(dictionary) if dictionary else None
        )
        # A decompression context serves one thread at a time, and the API
        # runs queries on a thread pool.
        self._local = threading.local()

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @staticmethod
    def files(stem: str) -> Tuple[str, str, str]:
        """The names of a store's blob, offsets and dictionary files."""
        return f"{stem}.bin", f"{stem}_offsets.npy", f"{stem}.dict"

    @classmethod
    def exists(cls, directory: Union[str, Path], stem: str) -> bool:
        """Whether *directory* holds the store named *stem*."""
        return all((Path(directory) / name).exists() for name in cls.files(stem))

    @classmethod
    def build(
        cls,
        directory: Union[str, Path],
        stem: str,
        count: int,
        get_record: GetRecord,
        level: int = COMPRESSION_LEVEL,
    ) -> "RecordStore":
        """Write the store for indices ``0..count-1`` and open it.

        Args:
            directory: Where the three files go.
            stem: The store's name (see :meth:`files`).
            count: How many indices the store covers.
            get_record: The record at an index, or None.  Called for a
                spread of indices first, to train the dictionary, then for
                every index in order.
            level: zstd compression level.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        blob_name, offsets_name, dictionary_name = cls.files(stem)

        step = max(1, count // _DICTIONARY_SAMPLES)
        samples = [get_record(i) for i in range(0, count, step)]
        dictionary = train_dictionary([bytes(s) for s in samples if s])
        del samples

        compressor = _compressor(dictionary, level)
        lengths = np.zeros(count + 1, dtype=np.int64)
        # Written beside the final names and moved over them at the end, so
        # a process that has an earlier store of this name mapped keeps the
        # file it opened.
        scratch = directory / (blob_name + ".tmp")
        with open(scratch, "wb") as blob:
            for start in range(0, count, _BATCH):
                stop = min(start + _BATCH, count)
                records = [get_record(i) for i in range(start, stop)]
                present = [i for i, record in enumerate(records) if record]
                frames = _compress_all(
                    compressor, [bytes(records[i] or b"") for i in present]
                )
                for i, frame in zip(present, frames):
                    lengths[start + i + 1] = len(frame)
                blob.write(b"".join(frames))
        offsets = np.cumsum(lengths)
        if int(offsets[-1]) <= _UINT32_MAX:
            offsets = offsets.astype(np.uint32)
        scratch.replace(directory / blob_name)
        np.save(directory / offsets_name, offsets)
        (directory / dictionary_name).write_bytes(dictionary)
        return cls.load(directory, stem)

    @classmethod
    def load(
        cls, directory: Union[str, Path], stem: str, in_memory: bool = False
    ) -> "RecordStore":
        """Open the files :meth:`build` wrote, memory-mapped unless *in_memory*."""
        directory = Path(directory)
        blob_name, offsets_name, dictionary_name = cls.files(stem)
        path = directory / blob_name
        blob: Blob
        if in_memory or path.stat().st_size == 0:
            # mmap cannot map an empty file (a store with no records)
            blob = path.read_bytes()
        else:
            with open(path, "rb") as f:
                blob = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        offsets = np.load(directory / offsets_name, mmap_mode="r")
        offsets = np.array(offsets) if in_memory else np.asarray(offsets)
        return cls(blob, offsets, (directory / dictionary_name).read_bytes())

    def _decompress(self) -> Callable[[bytes], bytes]:
        """This thread's decompress function."""
        decompress: Optional[Callable[[bytes], bytes]] = getattr(
            self._local, "decompress", None
        )
        if decompress is None:
            context = (
                zstandard.ZstdDecompressor(dict_data=self._dictionary)
                if self._dictionary is not None
                else zstandard.ZstdDecompressor()
            )
            decompress = self._local.decompress = context.decompress
        return decompress

    def get(self, index: int) -> Optional[bytes]:
        """The record at *index*, or None if it has none (or is out of range)."""
        if not 0 <= index < len(self):
            return None
        start, end = int(self.offsets[index]), int(self.offsets[index + 1])
        if end <= start:
            return None
        return self._decompress()(self._blob[start:end])

    def get_many(self, indices: Iterable[int]) -> List[Optional[bytes]]:
        """The record (or None) at each of *indices*, in the order given."""
        idx = (
            indices.astype(np.int64, copy=False)
            if isinstance(indices, np.ndarray)
            else np.fromiter(indices, dtype=np.int64)
        )
        if not len(idx):
            return []
        offsets = self.offsets
        if int(idx.min()) < 0 or int(idx.max()) >= len(self):
            # An index the store does not cover has no record: give it an
            # empty span.
            idx = np.where((idx >= 0) & (idx < len(self)), idx, -1)
            starts = np.where(idx >= 0, offsets[idx], 0).tolist()
            ends = np.where(idx >= 0, offsets[idx + 1], 0).tolist()
        else:
            starts, ends = offsets[idx].tolist(), offsets[idx + 1].tolist()
        blob, decompress = self._blob, self._decompress()
        return [
            decompress(blob[start:end]) if end > start else None
            for start, end in zip(starts, ends)
        ]

    def items(self) -> Iterator[Tuple[int, bytes]]:
        """``(index, record)`` for every index that has a record, in order."""
        blob, decompress = self._blob, self._decompress()
        chunk = 100_000
        for first in range(0, len(self), chunk):
            bounds = self.offsets[first : first + chunk + 1].tolist()
            for i in range(len(bounds) - 1):
                if bounds[i + 1] > bounds[i]:
                    yield first + i, decompress(blob[bounds[i] : bounds[i + 1]])

    def nbytes(self) -> int:
        """Bytes the store's blob and offsets take."""
        return len(self._blob) + int(self.offsets.nbytes)

    def close(self) -> None:
        """Release the memory map, if any."""
        if isinstance(self._blob, mmap.mmap):
            self._blob.close()
        self._blob = b""

    def __enter__(self) -> "RecordStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class RecordSpool:
    """Build-time scratch file of records, written in any order of arrival
    and read back by index.

    A graph's edges arrive in source order and are stored in CSR order, so
    the build spools each edge's record as it reads it and then hands them
    to :meth:`RecordStore.build` in the sorted order.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     spool = RecordSpool(Path(d) / "spool.tmp", 3)
        ...     spool.add(0, b"a"); spool.add(2, b"ccc")
        ...     spool.finish()
        ...     got = spool.get(0), spool.get(1), spool.get(2)
        ...     spool.close()
        >>> got
        (b'a', None, b'ccc')
    """

    def __init__(self, path: Union[str, Path], count: int):
        self._path = Path(path)
        self._file = open(self._path, "wb")
        self._offsets = np.zeros(count + 1, dtype=np.int64)
        self._last = -1
        self._blob: Blob = b""
        self.records = 0

    def add(self, index: int, record: bytes) -> None:
        """Append the record for *index*; indices must ascend."""
        if index <= self._last:
            raise ValueError("records must be added in ascending index order")
        self._last = index
        self._offsets[index + 1] = len(record)
        self._file.write(record)
        self.records += 1

    def finish(self) -> None:
        """Stop writing; the spool can be read from now on."""
        self._file.close()
        np.cumsum(self._offsets, out=self._offsets)
        if self._path.stat().st_size:
            with open(self._path, "rb") as f:
                self._blob = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def get(self, index: int) -> Optional[bytes]:
        start, end = int(self._offsets[index]), int(self._offsets[index + 1])
        return self._blob[start:end] if end > start else None

    def close(self) -> None:
        """Release and delete the scratch file."""
        if not self._file.closed:
            self._file.close()
        if isinstance(self._blob, mmap.mmap):
            self._blob.close()
        self._blob = b""
        self._path.unlink(missing_ok=True)
