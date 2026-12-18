# Copyright (c) OpenMMLab. All rights reserved.
"""Parallel byte-range loader for large DeepSeek-V4.1 Engram embedding tables.

Streams ``layers.{1,14}.engram.embed.{weight,scale}`` (91.55 GiB + 2.86 GiB each)
directly from local safetensors files or S3 (unsigned/signed, path-style) using
64-128 MiB parallel byte-range reads. All tensors are stored as raw ``uint8``
views (never numeric ``.copy_()`` on ``float8_e8m0fnu``).

Supports two placements:
- ``gpu``: row-sharded directly into HBM via bounded per-worker CPU staging buffers.
- ``cpu``: single shared ``/dev/shm`` file mapped across all ranks in ``tp_group``,
  populated in parallel ``1 / world_size`` row slices and unlinked immediately
  after all ranks have ``mmap``'d it (auto-reclaimed by the OS even on ``SIGKILL``).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import mmap
import os
import os.path as osp
import struct
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import torch
import torch.distributed as dist

from lmdeploy.utils import get_logger, get_runai_s3_credentials, get_runai_s3_endpoint

logger = get_logger('lmdeploy')

_MAX_HEADER_SIZE = 100 * 1024 * 1024
_DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024
_SAFE_WEIGHTS_INDEX_NAME = 'model.safetensors.index.json'
_SAFE_WEIGHTS_NAME = 'model.safetensors'

_CUDA_HOST_REGISTER_PORTABLE = 0x01
_CUDA_HOST_REGISTER_MAPPED = 0x02
_CUDA_HOST_REGISTER_READ_ONLY = 0x08
_CUDA_HOST_REGISTER_UVA_RO = (
    _CUDA_HOST_REGISTER_PORTABLE | _CUDA_HOST_REGISTER_MAPPED | _CUDA_HOST_REGISTER_READ_ONLY
)
_ENGRAM_CPU_UVA_ENV = 'LMDEPLOY_ENGRAM_CPU_UVA'
_CUDART_LOCK = threading.Lock()
_CUDART_LOADED = False
_CUDART_LIB: Any = None


def _cpu_uva_enabled() -> bool:
    return os.getenv(_ENGRAM_CPU_UVA_ENV, '1').strip().lower() not in ('0', 'false', 'no', 'off')


def _load_cudart():
    """Lazily load ``libcudart`` for ``cudaHostRegister`` / ``cudaHostGetDevicePointer``."""
    global _CUDART_LOADED, _CUDART_LIB
    if _CUDART_LOADED:
        return _CUDART_LIB
    with _CUDART_LOCK:
        if _CUDART_LOADED:
            return _CUDART_LIB
        candidates: list[str] = ['libcudart.so', '/usr/local/cuda/lib64/libcudart.so']
        for pkg_name, lib_name in (('nvidia.cu13', 'libcudart.so.13'), ('nvidia.cuda_runtime', 'libcudart.so.12')):
            try:
                pkg = __import__(pkg_name, fromlist=['__path__'])
                for base in getattr(pkg, '__path__', ()):
                    candidates.append(osp.join(base, 'lib', lib_name))
            except Exception:
                pass
        found = ctypes.util.find_library('cudart')
        if found:
            candidates.append(found)
        lib = None
        for path in candidates:
            try:
                cand = ctypes.CDLL(path)
                cand.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
                cand.cudaHostRegister.restype = ctypes.c_int
                cand.cudaHostUnregister.argtypes = [ctypes.c_void_p]
                cand.cudaHostUnregister.restype = ctypes.c_int
                cand.cudaHostGetDevicePointer.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_void_p,
                    ctypes.c_uint,
                ]
                cand.cudaHostGetDevicePointer.restype = ctypes.c_int
                cand.cudaGetErrorString.argtypes = [ctypes.c_int]
                cand.cudaGetErrorString.restype = ctypes.c_char_p
                cand.cudaGetLastError.argtypes = []
                cand.cudaGetLastError.restype = ctypes.c_int
                lib = cand
                break
            except OSError:
                continue
        _CUDART_LIB = lib
        _CUDART_LOADED = True
        return _CUDART_LIB


class _CudaArrayView:
    """Zero-copy ``__cuda_array_interface__`` wrapper around a raw UVA pointer.

    PyTorch's ``torch.as_tensor`` rejects ``read_only=True`` in the interface tuple, so
    we pass ``False`` here even when ``cudaHostRegister`` uses ``READ_ONLY`` (``0x0B``).
    """

    def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str = '|u1'):
        self.__cuda_array_interface__ = {
            'shape': shape,
            'typestr': typestr,
            'data': (int(ptr), False),
            'version': 3,
        }


@dataclass(frozen=True)
class TensorLocation:
    """Byte-range location of a single tensor inside a safetensors shard."""

    shard_name: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start


class ShmTableHandle:
    """Owns the ``mmap`` (and optional CUDA UVA registration) backing a ``/dev/shm`` table."""

    def __init__(self, mm: mmap.mmap, path: str, unlinked: bool = True):
        self._mm: mmap.mmap | None = mm
        self.path = path
        self.unlinked = unlinked
        self._cudart: Any = None
        self._registered_host_ptr: int | None = None
        self._registered_dev_ptr: int | None = None
        self._uva_device: torch.device | None = None
        self.uva_weight: torch.Tensor | None = None
        self.uva_scale: torch.Tensor | None = None

    @property
    def has_uva(self) -> bool:
        return self.uva_weight is not None and self.uva_scale is not None

    def register_uva(
        self,
        weight_shape: tuple[int, int],
        scale_shape: tuple[int, int],
        scale_offset: int,
        total_bytes: int,
        device: torch.device | str | None = None,
    ) -> tuple[bool, float]:
        """Register the ``mmap`` with ``cudaHostRegister`` (``mapped|portable|readonly``).

        Returns ``(registered, elapsed_seconds)``. On failure, logs a warning and leaves
        the handle usable for host-only ``cpu_sync`` fallback.
        """
        if self._mm is None:
            return False, 0.0
        if self.has_uva:
            return True, 0.0
        if device is not None and torch.device(device).type != 'cuda':
            return False, 0.0
        if not torch.cuda.is_available():
            return False, 0.0
        cudart = _load_cudart()
        if cudart is None:
            logger.warning('Engram CPU UVA disabled: libcudart could not be loaded; falling back to CPU sync gather.')
            return False, 0.0

        cuda_dev = torch.device(device) if device is not None else torch.device('cuda', torch.cuda.current_device())
        if cuda_dev.index is None:
            cuda_dev = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(cuda_dev)
        if not torch.cuda.is_initialized():
            _ = torch.empty(0, device=cuda_dev)

        buf_view = ctypes.c_char.from_buffer(self._mm)
        host_ptr = ctypes.addressof(buf_view)
        del buf_view

        t0 = time.perf_counter()
        rc = cudart.cudaHostRegister(
            ctypes.c_void_p(host_ptr),
            ctypes.c_size_t(total_bytes),
            ctypes.c_uint(_CUDA_HOST_REGISTER_UVA_RO),
        )
        elapsed = time.perf_counter() - t0
        if rc != 0:
            err = cudart.cudaGetErrorString(rc).decode('utf-8', errors='replace')
            if hasattr(cudart, 'cudaGetLastError'):
                cudart.cudaGetLastError()
            logger.warning(
                'Engram cudaHostRegister(%.2f GiB, 0x%x) failed (rc=%d: %s); falling back to CPU sync gather.',
                total_bytes / (1024**3),
                _CUDA_HOST_REGISTER_UVA_RO,
                rc,
                err,
            )
            return False, elapsed

        dev_ptr = ctypes.c_void_p(0)
        rc_dp = cudart.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), ctypes.c_uint(0))
        if rc_dp != 0 or not dev_ptr.value:
            err = cudart.cudaGetErrorString(rc_dp).decode('utf-8', errors='replace')
            cudart.cudaHostUnregister(ctypes.c_void_p(host_ptr))
            if hasattr(cudart, 'cudaGetLastError'):
                cudart.cudaGetLastError()
            logger.warning(
                'Engram cudaHostGetDevicePointer failed (rc=%d: %s); falling back to CPU sync gather.',
                rc_dp,
                err,
            )
            return False, elapsed

        try:
            uva_w = torch.as_tensor(_CudaArrayView(dev_ptr.value, weight_shape), device=cuda_dev)
            uva_s = torch.as_tensor(_CudaArrayView(dev_ptr.value + scale_offset, scale_shape), device=cuda_dev)
        except Exception as exc:
            cudart.cudaHostUnregister(ctypes.c_void_p(host_ptr))
            logger.warning('Engram UVA tensor wrap failed (%s); falling back to CPU sync gather.', exc)
            return False, elapsed

        self._cudart = cudart
        self._registered_host_ptr = host_ptr
        self._registered_dev_ptr = int(dev_ptr.value)
        self._uva_device = cuda_dev
        self.uva_weight = uva_w
        self.uva_scale = uva_s
        return True, elapsed

    def close(self) -> None:
        """Unregister UVA (strictly before ``mm.close()``) and close the mapping (idempotent)."""
        self.uva_weight = None
        self.uva_scale = None
        host_ptr = self._registered_host_ptr
        cudart = self._cudart
        uva_dev = self._uva_device
        self._registered_host_ptr = None
        self._registered_dev_ptr = None
        self._cudart = None
        self._uva_device = None
        if host_ptr is not None and cudart is not None:
            finalizing = sys is None or sys.is_finalizing()
            if not finalizing and torch is not None and torch.cuda.is_initialized():
                try:
                    torch.cuda.synchronize(uva_dev)
                except Exception:
                    pass
            try:
                rc = cudart.cudaHostUnregister(ctypes.c_void_p(host_ptr))
                if rc != 0 and not finalizing and logger is not None:
                    err = cudart.cudaGetErrorString(rc).decode('utf-8', errors='replace')
                    logger.warning('Engram cudaHostUnregister failed (rc=%d: %s).', rc, err)
            except Exception:
                pass
        mm = self._mm
        self._mm = None
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                if logger is not None:
                    logger.debug('Deferred closing Engram shm mmap because exported tensor views remain.')
        if not self.unlinked:
            self.unlinked = True
            try:
                os.unlink(self.path)
            except (FileNotFoundError, TypeError):
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _validate_shard_name(shard_name: str) -> None:
    if (not isinstance(shard_name, str) or not shard_name.endswith('.safetensors') or '\\' in shard_name
            or any(part in ('', '.', '..') for part in shard_name.split('/'))):
        raise ValueError(f'Unsafe safetensors shard name: {shard_name!r}')


def _parse_s3_uri(runai_uri: str, shard_name: str) -> tuple[str, str]:
    parsed = urlsplit(runai_uri)
    if parsed.scheme != 's3' or not parsed.netloc:
        raise ValueError(f'Invalid S3 URI: {runai_uri!r}')
    prefix = parsed.path.lstrip('/').rstrip('/')
    key = f'{prefix}/{shard_name}' if prefix else shard_name
    return parsed.netloc, key


def build_engram_s3_client(max_workers: int = 8):
    """Build a boto3 S3 client reusing LMDeploy's Run:ai S3 settings."""
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    endpoint = get_runai_s3_endpoint()
    region = os.getenv('AWS_DEFAULT_REGION') or os.getenv('AWS_REGION')
    access_key = None
    secret_key = None
    session_token = None
    try:
        creds = get_runai_s3_credentials()
    except ImportError:
        creds = None
    if creds is not None:
        endpoint = getattr(creds, 'endpoint', None) or endpoint
        region = getattr(creds, 'region_name', None) or region
        access_key = getattr(creds, 'access_key_id', None)
        secret_key = getattr(creds, 'secret_access_key', None)
        session_token = getattr(creds, 'session_token', None)

    cfg_kwargs: dict[str, Any] = {
        'max_pool_connections': max(32, max_workers * 2),
        'retries': {
            'max_attempts': 5,
            'mode': 'standard'
        },
    }
    if os.getenv('RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING') == '0':
        cfg_kwargs['s3'] = {'addressing_style': 'path'}
    if os.getenv('RUNAI_STREAMER_S3_UNSIGNED') == '1':
        cfg_kwargs['signature_version'] = UNSIGNED
        access_key = None
        secret_key = None
        session_token = None

    client_kwargs: dict[str, Any] = {'config': Config(**cfg_kwargs)}
    if endpoint:
        client_kwargs['endpoint_url'] = endpoint
    if region:
        client_kwargs['region_name'] = region
    if access_key is not None and secret_key is not None:
        client_kwargs['aws_access_key_id'] = access_key
        client_kwargs['aws_secret_access_key'] = secret_key
        if session_token is not None:
            client_kwargs['aws_session_token'] = session_token
    return boto3.client('s3', **client_kwargs)


def _read_s3_bytes(s3_client, bucket: str, key: str, start: int, length: int) -> bytes:
    if length == 0:
        return b''
    resp = s3_client.get_object(Bucket=bucket, Key=key, Range=f'bytes={start}-{start + length - 1}')
    body = resp['Body']
    try:
        data = body.read()
    finally:
        close_fn = getattr(body, 'close', None)
        if close_fn is not None:
            close_fn()
    if len(data) != length:
        raise EOFError(f'Short S3 read for s3://{bucket}/{key} [{start}, {start + length}): got {len(data)} bytes')
    return data


def _read_s3_into(s3_client, bucket: str, key: str, start: int, dst_mv: memoryview) -> None:
    length = len(dst_mv)
    if length == 0:
        return
    resp = s3_client.get_object(Bucket=bucket, Key=key, Range=f'bytes={start}-{start + length - 1}')
    body = resp['Body']
    try:
        readinto = getattr(body, 'readinto', None)
        offset = 0
        if readinto is not None:
            while offset < length:
                n = readinto(dst_mv[offset:])
                if not n:
                    break
                offset += n
        else:
            while offset < length:
                chunk = body.read(min(4 * 1024 * 1024, length - offset))
                if not chunk:
                    break
                end = offset + len(chunk)
                dst_mv[offset:end] = chunk
                offset = end
    finally:
        close_fn = getattr(body, 'close', None)
        if close_fn is not None:
            close_fn()
    if offset != length:
        raise EOFError(f'Short S3 read for s3://{bucket}/{key} [{start}, {start + length}): got {offset} bytes')


def _read_local_into(file_obj, start: int, dst_mv: memoryview, path: str) -> None:
    length = len(dst_mv)
    if length == 0:
        return
    file_obj.seek(start)
    offset = 0
    while offset < length:
        n = file_obj.readinto(dst_mv[offset:])
        if not n:
            break
        offset += n
    if offset != length:
        raise EOFError(f'Short file read for {path} [{start}, {start + length}): got {offset} bytes')


def read_safetensors_header(
    model_path: str,
    shard_name: str,
    runai_uri: str | None = None,
    s3_client=None,
) -> tuple[int, dict[str, Any]]:
    """Read and parse the 8-byte header length + JSON header of a safetensors shard."""
    _validate_shard_name(shard_name)
    if runai_uri is not None:
        bucket, key = _parse_s3_uri(runai_uri, shard_name)
        client = s3_client if s3_client is not None else build_engram_s3_client(max_workers=1)
        len_bytes = _read_s3_bytes(client, bucket, key, 0, 8)
        header_len = struct.unpack('<Q', len_bytes)[0]
        if header_len == 0 or header_len > _MAX_HEADER_SIZE:
            raise ValueError(f'Invalid safetensors header length {header_len} for s3://{bucket}/{key}')
        header_bytes = _read_s3_bytes(client, bucket, key, 8, header_len)
    else:
        shard_path = osp.join(model_path, shard_name)
        with open(shard_path, 'rb') as f:
            len_bytes = f.read(8)
            if len(len_bytes) != 8:
                raise EOFError(f'Truncated safetensors header length in {shard_path}')
            header_len = struct.unpack('<Q', len_bytes)[0]
            if header_len == 0 or header_len > _MAX_HEADER_SIZE:
                raise ValueError(f'Invalid safetensors header length {header_len} in {shard_path}')
            header_bytes = f.read(header_len)
            if len(header_bytes) != header_len:
                raise EOFError(f'Truncated safetensors header in {shard_path}')
    header = json.loads(header_bytes.decode('utf-8'))
    return 8 + header_len, header


def resolve_engram_tensor_locs(
    model_path: str,
    tensor_names: tuple[str, ...] | list[str],
    runai_uri: str | None = None,
    s3_client=None,
) -> dict[str, TensorLocation]:
    """Resolve absolute file/object byte offsets for each named tensor."""
    index_path = osp.join(model_path, _SAFE_WEIGHTS_INDEX_NAME)
    if osp.isfile(index_path):
        with open(index_path, encoding='utf-8') as f:
            weight_map = json.load(f)['weight_map']
        shard_by_name = {}
        for name in tensor_names:
            if name not in weight_map:
                raise KeyError(f'Tensor {name!r} not found in {index_path}')
            shard_by_name[name] = weight_map[name]
    else:
        shard_by_name = {name: _SAFE_WEIGHTS_NAME for name in tensor_names}

    headers_cache: dict[str, tuple[int, dict[str, Any]]] = {}
    locs: dict[str, TensorLocation] = {}
    for name in tensor_names:
        shard = shard_by_name[name]
        if shard not in headers_cache:
            headers_cache[shard] = read_safetensors_header(model_path, shard, runai_uri=runai_uri, s3_client=s3_client)
        data_base, header = headers_cache[shard]
        if name not in header:
            raise KeyError(f'Tensor {name!r} missing from header of shard {shard!r}')
        meta = header[name]
        rel_start, rel_end = meta['data_offsets']
        locs[name] = TensorLocation(
            shard_name=shard,
            dtype=meta['dtype'],
            shape=tuple(int(x) for x in meta['shape']),
            data_start=data_base + int(rel_start),
            data_end=data_base + int(rel_end),
        )
    return locs


def unwrap_dist_group(tp_group, prefer_cpu: bool = False):
    """Extract ``(ProcessGroup | None, world_size, rank)`` from a group or ``DistGroup``."""
    if tp_group is None:
        return None, 1, 0
    if hasattr(tp_group, 'gpu_group') and hasattr(tp_group, 'rank'):
        pg = (tp_group.cpu_group
              if (prefer_cpu and getattr(tp_group, 'cpu_group', None) is not None) else tp_group.gpu_group)
        if pg is None:
            return None, 1, 0
        ws = getattr(tp_group, 'world_size', None)
        if ws is None:
            ws = dist.get_world_size(group=pg) if dist.is_initialized() else 1
        ws_int = int(ws)
        rank = int(tp_group.rank) if ws_int > 1 else 0
        return pg, ws_int, rank
    if not dist.is_initialized():
        return None, 1, 0
    return tp_group, dist.get_world_size(group=tp_group), dist.get_rank(group=tp_group)


def _broadcast_run_id(pg, rank: int, world_size: int) -> str:
    if pg is None or world_size <= 1:
        return uuid.uuid4().hex[:12]
    obj = [uuid.uuid4().hex[:12] if rank == 0 else None]
    src = 0 if pg is dist.group.WORLD else dist.get_global_rank(pg, 0)
    dist.broadcast_object_list(obj, src=src, group=pg)
    assert isinstance(obj[0], str)
    return obj[0]


def _resolve_chunk_bytes(chunk_bytes: int | None) -> int:
    if chunk_bytes is not None:
        if chunk_bytes <= 0:
            raise ValueError(f'chunk_bytes must be positive, got {chunk_bytes}')
        return chunk_bytes
    env_mb = os.getenv('LMDEPLOY_ENGRAM_CHUNK_MB')
    if env_mb:
        return max(1, int(env_mb)) * 1024 * 1024
    return _DEFAULT_CHUNK_BYTES


def _resolve_max_workers(max_workers: int | None, runai_config: dict | None, is_s3: bool) -> int:
    if max_workers is not None:
        return max(1, int(max_workers))
    if runai_config and runai_config.get('concurrency') is not None:
        return max(1, min(16, int(runai_config['concurrency'])))
    return 8 if is_s3 else 8


def _make_range_tasks(
    loc: TensorLocation,
    row_start: int,
    row_end: int,
    row_bytes: int,
    chunk_bytes: int,
) -> list[tuple[int, int, int]]:
    """Return ``(file_offset, rel_dst_offset, length)`` tuples covering ``[row_start, row_end)``."""
    if row_end <= row_start or row_bytes == 0:
        return []
    aligned_chunk = max(row_bytes, (chunk_bytes // row_bytes) * row_bytes)
    byte_start = row_start * row_bytes
    byte_end = row_end * row_bytes
    tasks: list[tuple[int, int, int]] = []
    cur = byte_start
    while cur < byte_end:
        length = min(aligned_chunk, byte_end - cur)
        tasks.append((loc.data_start + cur, cur - byte_start, length))
        cur += length
    return tasks


def _stream_ranges_into_cpu(
    model_path: str,
    shard_name: str,
    tasks: list[tuple[int, int, int]],
    dst_flat_u8: torch.Tensor,
    base_dst_offset: int,
    runai_uri: str | None,
    s3_client,
    max_workers: int,
) -> None:
    if not tasks:
        return
    dst_np = dst_flat_u8.numpy()
    if runai_uri is not None:
        bucket, key = _parse_s3_uri(runai_uri, shard_name)

        def _worker_s3(task: tuple[int, int, int]) -> None:
            file_off, rel_off, length = task
            dst_off = base_dst_offset + rel_off
            _read_s3_into(s3_client, bucket, key, file_off, memoryview(dst_np[dst_off:dst_off + length]))

        if max_workers == 1 or len(tasks) == 1:
            for t in tasks:
                _worker_s3(t)
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
                for _ in pool.map(_worker_s3, tasks):
                    pass
    else:
        shard_path = osp.join(model_path, shard_name)
        tls = threading.local()
        opened: list[Any] = []
        opened_lock = threading.Lock()

        def _get_file():
            f = getattr(tls, 'f', None)
            if f is None:
                f = open(shard_path, 'rb')
                tls.f = f
                with opened_lock:
                    opened.append(f)
            return f

        def _worker_local(task: tuple[int, int, int]) -> None:
            file_off, rel_off, length = task
            dst_off = base_dst_offset + rel_off
            _read_local_into(_get_file(), file_off, memoryview(dst_np[dst_off:dst_off + length]), shard_path)

        try:
            if max_workers == 1 or len(tasks) == 1:
                for t in tasks:
                    _worker_local(t)
            else:
                with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
                    for _ in pool.map(_worker_local, tasks):
                        pass
        finally:
            for f in opened:
                f.close()


def _stream_ranges_into_gpu(
    model_path: str,
    shard_name: str,
    tasks: list[tuple[int, int, int]],
    dst_flat_u8: torch.Tensor,
    chunk_bytes: int,
    runai_uri: str | None,
    s3_client,
    max_workers: int,
) -> None:
    if not tasks:
        return
    device = dst_flat_u8.device
    use_cuda = device.type == 'cuda'
    if not use_cuda:
        _stream_ranges_into_cpu(model_path, shard_name, tasks, dst_flat_u8, 0, runai_uri, s3_client, max_workers)
        return

    max_len = max(length for _, _, length in tasks)
    buf_size = max(1, min(max_len, max(chunk_bytes, max_len)))
    n_workers = min(max_workers, len(tasks))
    tls = threading.local()
    opened: list[Any] = []
    opened_lock = threading.Lock()
    bucket_key = _parse_s3_uri(runai_uri, shard_name) if runai_uri is not None else None
    shard_path = osp.join(model_path, shard_name) if runai_uri is None else ''
    # Both torch.inference_mode and CUDA current device are thread-local; propagate both into workers.
    copy_ctx = torch.inference_mode if dst_flat_u8.is_inference() else torch.no_grad

    def _get_staging() -> torch.Tensor:
        buf = getattr(tls, 'buf', None)
        if buf is None:
            with torch.cuda.device(device):
                try:
                    buf = torch.empty(buf_size, dtype=torch.uint8, pin_memory=True)
                except RuntimeError:
                    buf = torch.empty(buf_size, dtype=torch.uint8)
            tls.buf = buf
        return buf

    def _get_file():
        f = getattr(tls, 'f', None)
        if f is None:
            f = open(shard_path, 'rb')
            tls.f = f
            with opened_lock:
                opened.append(f)
        return f

    def _worker(task: tuple[int, int, int]) -> None:
        file_off, rel_off, length = task
        buf = _get_staging()
        mv = memoryview(buf[:length].numpy())
        if bucket_key is not None:
            _read_s3_into(s3_client, bucket_key[0], bucket_key[1], file_off, mv)
        else:
            _read_local_into(_get_file(), file_off, mv, shard_path)
        with torch.cuda.device(device), copy_ctx():
            dst_flat_u8[rel_off:rel_off + length].copy_(buf[:length], non_blocking=False)

    try:
        if n_workers == 1:
            for t in tasks:
                _worker(t)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for _ in pool.map(_worker, tasks):
                    pass
    finally:
        for f in opened:
            f.close()


def _validate_tensor_loc(loc: TensorLocation, name: str, expected_dtype: str, expected_shape: tuple[int, int]) -> None:
    if loc.dtype != expected_dtype:
        raise ValueError(f'Expected dtype {expected_dtype} for {name}, got {loc.dtype}')
    if loc.shape != expected_shape:
        raise ValueError(f'Expected shape {expected_shape} for {name}, got {loc.shape}')
    expected_nbytes = expected_shape[0] * expected_shape[1]
    if loc.nbytes != expected_nbytes:
        raise ValueError(f'Byte-length mismatch for {name}: header says {loc.nbytes}, expected {expected_nbytes}')


def _open_shared_shm(
    shm_dir: str,
    shm_name: str,
    total_bytes: int,
    pg,
    rank: int,
    world_size: int,
) -> ShmTableHandle:
    os.makedirs(shm_dir, exist_ok=True)
    shm_path = osp.join(shm_dir, shm_name)
    created = False
    unlinked = False
    fd = -1
    try:
        if rank == 0:
            fd = os.open(shm_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            created = True
            os.ftruncate(fd, total_bytes)
        if pg is not None and world_size > 1:
            dist.barrier(group=pg)
        if rank != 0:
            fd = os.open(shm_path, os.O_RDWR)
        mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
        os.close(fd)
        fd = -1
        if pg is not None and world_size > 1:
            dist.barrier(group=pg)
        if rank == 0:
            os.unlink(shm_path)
            unlinked = True
        else:
            # Rank 0 unlinks for the group; mark unlinked so non-zero ranks never double-unlink.
            unlinked = True
        if pg is not None and world_size > 1:
            dist.barrier(group=pg)
        return ShmTableHandle(mm, shm_path, unlinked=unlinked)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        if created and not unlinked:
            try:
                os.unlink(shm_path)
            except FileNotFoundError:
                pass
        raise


def load_engram_weights(
    model_path: str,
    weight_name: str,
    scale_name: str,
    num_embeddings: int,
    head_dim: int,
    block_size: int = 32,
    *,
    layer_id: int = 0,
    placement: str = 'cpu',
    device: torch.device | str | None = None,
    runai_uri: str | None = None,
    tp_group=None,
    runai_config: dict | None = None,
    chunk_bytes: int | None = None,
    max_workers: int | None = None,
    shm_dir: str = '/dev/shm',
    s3_client=None,
) -> tuple[torch.Tensor, torch.Tensor, int, int, ShmTableHandle | None]:
    """Load Engram ``weight`` (``F8_E4M3``) and ``scale`` (``F8_E8M0``) as raw ``uint8``.

    Returns:
        ``(weight_u8, scale_u8, vocab_start_idx, vocab_end_idx, shm_handle)``
    """
    if placement not in ('cpu', 'gpu'):
        raise ValueError(f'Unsupported Engram placement: {placement!r} (expected "cpu" or "gpu")')
    if head_dim % block_size != 0:
        raise ValueError(f'head_dim ({head_dim}) must be divisible by block_size ({block_size})')
    scale_cols = head_dim // block_size

    workers = _resolve_max_workers(max_workers, runai_config, is_s3=runai_uri is not None)
    chunk_sz = _resolve_chunk_bytes(chunk_bytes)
    client = s3_client if (s3_client is not None or runai_uri is None) else build_engram_s3_client(workers)

    locs = resolve_engram_tensor_locs(model_path, (weight_name, scale_name), runai_uri=runai_uri, s3_client=client)
    w_loc = locs[weight_name]
    s_loc = locs[scale_name]
    _validate_tensor_loc(w_loc, weight_name, 'F8_E4M3', (num_embeddings, head_dim))
    _validate_tensor_loc(s_loc, scale_name, 'F8_E8M0', (num_embeddings, scale_cols))

    t_load0 = time.perf_counter()
    if placement == 'gpu':
        _, world_size, rank = unwrap_dist_group(tp_group, prefer_cpu=False)
        target_device = torch.device(device) if device is not None else torch.device('cuda')
        part = (num_embeddings + world_size - 1) // world_size
        vocab_start = rank * part
        vocab_end = vocab_start + part
        valid_end = min(vocab_end, num_embeddings)
        valid_rows = max(0, valid_end - vocab_start)

        weight_u8 = torch.empty((part, head_dim), dtype=torch.uint8, device=target_device)
        scale_u8 = torch.empty((part, scale_cols), dtype=torch.uint8, device=target_device)
        if valid_rows < part:
            weight_u8[valid_rows:].zero_()
            scale_u8[valid_rows:].zero_()

        w_tasks = _make_range_tasks(w_loc, vocab_start, valid_end, head_dim, chunk_sz)
        s_tasks = _make_range_tasks(s_loc, vocab_start, valid_end, scale_cols, chunk_sz)
        _stream_ranges_into_gpu(model_path, w_loc.shard_name, w_tasks, weight_u8.view(-1), chunk_sz, runai_uri, client,
                                workers)
        _stream_ranges_into_gpu(model_path, s_loc.shard_name, s_tasks, scale_u8.view(-1), chunk_sz, runai_uri, client,
                                workers)
        logger.info(
            'Loaded Engram layer %d (gpu shard %d/%d, %.2f GiB) in %.2fs.',
            layer_id,
            rank,
            world_size,
            (valid_rows * (head_dim + scale_cols)) / (1024**3),
            time.perf_counter() - t_load0,
        )
        return weight_u8, scale_u8, vocab_start, vocab_end, None

    # CPU placement: single shared /dev/shm mapping populated in parallel across ranks.
    pg, world_size, rank = unwrap_dist_group(tp_group, prefer_cpu=True)
    part = (num_embeddings + world_size - 1) // world_size
    row_start = rank * part
    row_end = min(row_start + part, num_embeddings)

    page_size = os.sysconf('SC_PAGE_SIZE')
    weight_bytes = num_embeddings * head_dim
    scale_bytes = num_embeddings * scale_cols
    scale_offset = ((weight_bytes + page_size - 1) // page_size) * page_size
    total_bytes = max(page_size, scale_offset + scale_bytes)

    source_id = runai_uri if runai_uri is not None else osp.realpath(model_path)
    ckpt_hash = hashlib.sha256(f'{source_id}\0{weight_name}'.encode()).hexdigest()[:12]
    run_id = _broadcast_run_id(pg, rank, world_size)
    shm_name = f'lmdeploy_v41_engram_{ckpt_hash}_L{layer_id}_{run_id}.bin'
    handle = _open_shared_shm(shm_dir, shm_name, total_bytes, pg, rank, world_size)
    assert handle._mm is not None

    uva_ok = False
    uva_reg_s = 0.0
    uva_total_s = 0.0
    try:
        if hasattr(mmap, 'MADV_SEQUENTIAL'):
            try:
                handle._mm.madvise(mmap.MADV_SEQUENTIAL)
            except OSError:
                pass
        full_u8 = torch.frombuffer(handle._mm, dtype=torch.uint8)
        weight_u8 = full_u8[:weight_bytes].view(num_embeddings, head_dim)
        scale_u8 = full_u8[scale_offset:scale_offset + scale_bytes].view(num_embeddings, scale_cols)

        w_tasks = _make_range_tasks(w_loc, row_start, row_end, head_dim, chunk_sz)
        s_tasks = _make_range_tasks(s_loc, row_start, row_end, scale_cols, chunk_sz)
        _stream_ranges_into_cpu(model_path, w_loc.shard_name, w_tasks, full_u8, row_start * head_dim, runai_uri, client,
                                workers)
        _stream_ranges_into_cpu(model_path, s_loc.shard_name, s_tasks, full_u8, scale_offset + row_start * scale_cols,
                                runai_uri, client, workers)

        if pg is not None and world_size > 1:
            dist.barrier(group=pg)
        if hasattr(mmap, 'MADV_RANDOM'):
            try:
                handle._mm.madvise(mmap.MADV_RANDOM)
            except OSError:
                pass

        # Rank-serialized cudaHostRegister after all rows are faulted and file is unlinked
        # avoids kernel mmap_lock contention across concurrent ranks on the same shm inode.
        if _cpu_uva_enabled():
            t_uva0 = time.perf_counter()
            for r in range(world_size):
                if rank == r:
                    uva_ok, uva_reg_s = handle.register_uva(
                        (num_embeddings, head_dim),
                        (num_embeddings, scale_cols),
                        scale_offset,
                        total_bytes,
                        device=device,
                    )
                if pg is not None and world_size > 1:
                    dist.barrier(group=pg)
            uva_total_s = time.perf_counter() - t_uva0
    except BaseException:
        handle.close()
        raise

    if rank == 0:
        logger.info(
            'Loaded Engram layer %d (cpu shm, %.2f GiB, %d rank(s)) in %.2fs (UVA=%s, rank0_reg=%.2fs, all_reg=%.2fs).',
            layer_id,
            (weight_bytes + scale_bytes) / (1024**3),
            world_size,
            time.perf_counter() - t_load0,
            uva_ok,
            uva_reg_s,
            uva_total_s,
        )
    return weight_u8, scale_u8, 0, num_embeddings, handle
