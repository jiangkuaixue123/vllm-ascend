"""Overlap same-host KV socket receives with the previous Decode DMA."""

import logging
import socket
from itertools import cycle

import torch
from pd_host_staging_engine import (
    COUNT,
    HOST_TO_DEVICE,
    RANGE,
    RANGES_PER_COPY,
    SOCKET_TIMEOUT,
    STAGING_BYTES,
    receive_into,
    stage_addresses,
)
from pd_host_staging_engine import (
    HostStagingEngine as SerialHostStagingEngine,
)
from pd_sdma_chunks import read_bounded
from vllm.logger import logger as service_logger

logger = logging.getLogger(__name__)


class _ReadBuffer:
    def __init__(self):
        self.storage = torch.empty(
            STAGING_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True,
        )
        self.bytes = memoryview(self.storage.numpy())


class HostStagingEngine(SerialHostStagingEngine):
    """Use the campaign adapter's wire protocol with two Decode buffers."""

    def __init__(self, hostname, device, producer, socket_dir=None):
        super().__init__(
            hostname, device, producer, socket_dir,
            diagnostics_logger=None if producer else service_logger,
        )
        self._read_buffers = None
        self._read_stream = None
        self._read_copy = None

    def _finish_read_copy(self):
        if self._read_copy is None:
            return
        try:
            self._read_stream.synchronize()
        except BaseException:
            self.failed_dma.append(self._read_copy)
            raise
        self._read_copy = None

    def _start_read_copy(self, buffer, source, destination, sizes):
        descriptors = tuple(
            torch.tensor(values, dtype=torch.int64)
            for values in (source, destination, sizes)
        )
        # A partial submission may still reference these buffers and descriptors.
        self._read_copy = (buffer, descriptors)
        try:
            with torch.npu.stream(self._read_stream):
                torch.ops._C_ascend.swap_blocks_batch(*descriptors, HOST_TO_DEVICE)
        except BaseException:
            self.failed_dma.append(self._read_copy)
            raise

    def _receive(self, port, session, local_addresses, remote_addresses, sizes):
        if self._read_buffers is None:
            self._read_stream = torch.npu.Stream(device=self.device)
            self._read_buffers = (_ReadBuffer(), _ReadBuffer())
            service_logger.info("Decode KV pulls use two pinned receive buffers")

        buffers = cycle(self._read_buffers)
        token = memoryview(bytearray(1))
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(SOCKET_TIMEOUT)
            connection.connect(str(self.directory / f"{port}.sock"))

            def receive(_session, destination, source, chunk_sizes):
                self._check_ranges(destination, chunk_sizes)
                header = COUNT.pack(len(chunk_sizes)) + b"".join(
                    RANGE.pack(address, size) for address, size in zip(source, chunk_sizes)
                )
                connection.sendall(header)
                receive_into(connection, token)
                if token[0]:
                    return -1

                buffer = next(buffers)
                offsets, length = stage_addresses(buffer.storage.data_ptr(), chunk_sizes)
                receive_into(connection, buffer.bytes[:length])
                # Wait after receiving into the alternate buffer. Only one copy
                # can be outstanding and destination writes keep their order.
                self._finish_read_copy()
                self._start_read_copy(buffer, offsets, destination, chunk_sizes)
                return 0

            return read_bounded(
                receive, session, local_addresses, remote_addresses, sizes,
                max_ranges=RANGES_PER_COPY, max_bytes=STAGING_BYTES,
            )

    def _read_locked(self, session, port, local_addresses, remote_addresses, sizes):
        if self.producer:
            return super()._read_locked(
                session, port, local_addresses, remote_addresses, sizes,
            )
        with self.dma_lock:
            try:
                if self.failed_dma:
                    raise RuntimeError("Device DMA failed earlier in this worker")
                try:
                    return self._receive(
                        port, session, local_addresses, remote_addresses, sizes,
                    )
                finally:
                    # Drain on both the success and remote/socket failure paths.
                    self._finish_read_copy()
            except (EOFError, OSError, RuntimeError, ValueError):
                logger.exception("Same-host D KV pipelined staging read failed")
                return -1
