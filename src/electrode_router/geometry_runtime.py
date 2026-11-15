"""Bounded in-memory geometry reuse and deterministic thread-private GEOS work."""
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import sha256
from threading import Lock, local
import os
import psutil
import shapely


MIB = 1024 ** 2


_LOCAL = local()


_POOL = None


_POOL_LOCK = Lock()


_COUNTERS = {'parallel_batches': 0, 'maximum_parallel_width': 1,
             'thread_local_geometry_copies': 0, 'thread_local_geometry_hits': 0}


def thread_local_geometry(wkb, *, prepare=False):
    """Decode a private native geometry for the calling thread, reusing its copy.

    A prepared GEOS polygon has mutable lazy predicate indexes even when the
    Python geometry is immutable. Never query one prepared object from several
    threads. Serialize once in the submitting thread; only the WKB bytes cross
    the thread boundary. Two local entries bound retained domain variants.
    """
    if not isinstance(wkb, bytes):
        raise TypeError('Thread-local geometry requires WKB bytes, not a shared geometry')
    cache = getattr(_LOCAL, 'geometry_copies', None)
    if cache is None:
        cache = _LOCAL.geometry_copies = OrderedDict()
    key = (wkb, bool(prepare))
    geometry = cache.pop(key, None)
    if geometry is None:
        geometry = shapely.from_wkb(wkb)
        if prepare:
            shapely.prepare(geometry)
        with _POOL_LOCK:
            _COUNTERS['thread_local_geometry_copies'] += 1
    else:
        with _POOL_LOCK:
            _COUNTERS['thread_local_geometry_hits'] += 1
    cache[key] = geometry
    while len(cache) > 2:
        cache.popitem(last=False)
    return geometry


def available_cpus():
    try:
        return max(1, len(psutil.Process().cpu_affinity()))
    except (AttributeError, psutil.Error):
        return max(1, os.cpu_count() or 1)


def geometry_workers(task_count, bytes_per_task=0):
    """Share CPUs with other cases and leave memory for geometry temporaries."""
    cap = available_cpus()
    explicit = int(os.environ.get('GDS_GEOMETRY_THREADS', '0'))
    if explicit < 0:
        raise ValueError('GDS_GEOMETRY_THREADS must be nonnegative')
    if explicit:
        cap = min(cap, explicit)
    if bytes_per_task:
        vm = psutil.virtual_memory()
        reserve = max(1024 * MIB, int(vm.total * .08))
        headroom = max(0, vm.available - reserve)
        cap = min(cap, max(1, headroom // max(1, 4 * bytes_per_task)))
    return max(1, min(cap, task_count))


def _geometry_task(function, item):
    _LOCAL.active = True
    try:
        return function(item)
    finally:
        _LOCAL.active = False


def parallel_geometry_map(function, items, *, bytes_per_task=0):
    """Map independent geometry tasks, returning the original deterministic order.

    Workers never submit nested work to this pool. Only one wave is retained
    at once, bounding queued results even for a very large corridor graph.
    """
    global _POOL
    items = list(items)
    if not items:
        return []
    if len(items) == 1 or getattr(_LOCAL, 'active', False):
        return [function(item) for item in items]
    results = []
    start = 0
    counted = False
    while start < len(items):
        # Recheck CPU and memory headroom before each submitted wave.
        width = geometry_workers(len(items)-start, bytes_per_task)
        if width == 1:
            results.append(function(items[start]))
            start += 1
            continue
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ThreadPoolExecutor(max_workers=available_cpus(), thread_name_prefix='gds-geometry')
            pool = _POOL
            if not counted:
                _COUNTERS['parallel_batches'] += 1
                counted = True
            _COUNTERS['maximum_parallel_width'] = max(_COUNTERS['maximum_parallel_width'], width)
        futures = [pool.submit(_geometry_task, function, item)
                   for item in items[start:start + width]]
        # Drain every submitted task on error before the caller can mutate any
        # inputs. Result order cannot depend on thread scheduling.
        values = []
        error = None
        for future in futures:
            try:
                values.append(future.result())
            except BaseException as exc:
                error = error or exc
        if error is not None:
            raise error
        results.extend(values)
        start += width
    return results


class GeometryCache:
    """Weighted LRU with one builder for simultaneous identical requests."""
    def __init__(self, maximum_bytes):
        self.maximum_bytes = max(0, int(maximum_bytes))
        self.entries = OrderedDict()
        self.inflight = {}
        self.bytes = 0
        self.lock = Lock()
        self.hits = self.misses = self.waits = self.evictions = 0

    def get_or_build(self, key, build, weight):
        with self.lock:
            if key in self.entries:
                value, size = self.entries.pop(key)
                self.entries[key] = (value, size)
                self.hits += 1
                return value, True
            pending = self.inflight.get(key)
            owner = pending is None
            if owner:
                pending = Future()
                self.inflight[key] = pending
                self.misses += 1
            else:
                self.waits += 1
        if not owner:
            return pending.result(), True
        try:
            value = build()
            size = max(0, int(weight(value)))
            with self.lock:
                if size <= self.maximum_bytes and self.maximum_bytes:
                    while self.entries and self.bytes + size > self.maximum_bytes:
                        _, (_, old_size) = self.entries.popitem(last=False)
                        self.bytes -= old_size
                        self.evictions += 1
                    self.entries[key] = (value, size)
                    self.bytes += size
                self.inflight.pop(key)
                pending.set_result(value)
            return value, False
        except BaseException as exc:
            with self.lock:
                self.inflight.pop(key, None)
                pending.set_exception(exc)
            raise

    def snapshot(self):
        with self.lock:
            return {'hits': self.hits, 'misses': self.misses, 'shared_build_waits': self.waits,
                    'evictions': self.evictions, 'entries': len(self.entries),
                    'estimated_bytes': self.bytes, 'limit_bytes': self.maximum_bytes}


CACHE = GeometryCache(float(os.environ.get('GDS_GEOMETRY_CACHE_MB', '512')) * MIB)


def geometry_key(kind, geometries=(), parameters=(), *, unordered=False):
    digest = sha256(repr((kind, parameters)).encode('utf-8'))
    parts = [geometry.wkb for geometry in geometries]
    if unordered:
        parts.sort()
    for part in parts:
        digest.update(len(part).to_bytes(8, 'little'))
        digest.update(part)
    return digest.digest()


def runtime_snapshot():
    with _POOL_LOCK:
        counters = dict(_COUNTERS)
    return {**counters, 'cache': CACHE.snapshot()}
