"""Optional ESTUN/OmniHand feedback recording for one A2C run."""
from __future__ import annotations

import json
import math
import re
import socket
import threading
import time

from Omnihand.omnihand_usb_serial import OmniHandSerial

ARM_PORT = 8810
HAND_PERIOD = 0.020
ARM_FRAME = re.compile(rb"([PJ])\|(?:([0-9]{1,10})\|)?\[([^\[\]]+)\]")


class FeedbackCapture:
    def __init__(self, path):
        self.path = path
        self.output = path.open("x", encoding="utf-8", buffering=1)
        self.log_lock = threading.Lock()
        self.stop = threading.Event()
        self.workers = []

    def record(self, event, **fields):
        with self.log_lock:
            row = {"event": event, "pc_utc_ns": time.time_ns(),
                   "pc_monotonic_ns": time.perf_counter_ns(), **fields}
            self.output.write(json.dumps(row, allow_nan=False) + "\n")

    def _start(self, target, *args):
        worker = threading.Thread(target=target, args=args, name=target.__name__)
        self.workers.append(worker)
        worker.start()

    def start_arm(self, host):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.bind((host, ARM_PORT))
            listener.listen(1)
            listener.settimeout(0.2)
        except BaseException:
            listener.close()
            raise
        self._start(self._arm_loop, listener)
        print(f"[CAPTURE] ESTUN feedback listening on {host}:{ARM_PORT}")

    def _arm_loop(self, listener):
        with listener:
            while not self.stop.is_set():
                try:
                    conn, peer = listener.accept()
                except socket.timeout:
                    continue
                with conn:
                    self.record("arm_connected", peer=peer)
                    self._arm_stream(conn)
                self.record("arm_disconnected", peer=peer)

    def _arm_stream(self, conn):
        conn.settimeout(0.1)
        buffer = b""
        next_id = 1
        pending = None
        while True:
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                if self.stop.is_set():
                    break
                continue
            except OSError as exc:
                self.record("arm_socket_error", error=str(exc))
                break
            if not chunk:
                break
            received = time.perf_counter_ns()
            buffer += chunk
            while b";" in buffer:
                raw, buffer = buffer.split(b";", 1)
                match = ARM_FRAME.fullmatch(raw.strip()) if len(raw) <= 512 else None
                if match is None:
                    self.record("arm_invalid_frame", raw_hex=(raw + b";").hex(),
                                pc_rx_monotonic_ns=received, error="invalid frame")
                    if raw.strip().startswith(b"J|"):
                        pending = None
                    continue
                sample_id = int(match[2]) if match[2] is not None else None
                if match[2] is None:
                    if match[1] == b"P":
                        if pending is not None:
                            self.record("arm_missing_joints", sample_id=pending)
                        sample_id = pending = next_id
                        next_id += 1
                    else:
                        sample_id, pending = pending, None
                        if sample_id is None:
                            self.record("arm_unpaired_joints", raw_hex=(raw + b";").hex(),
                                        pc_rx_monotonic_ns=received)
                            continue
                self._record_arm_frame(raw, received, match, sample_id)
            if len(buffer) > 512:
                self.record("arm_unterminated_frame", raw_hex=buffer.hex())
                return
            if self.stop.is_set():
                break
        if buffer.strip():
            self.record("arm_partial_frame", raw_hex=buffer.hex())
        if pending is not None:
            self.record("arm_missing_joints", sample_id=pending)

    def _record_arm_frame(self, raw, received, match, sample_id):
        fields = {"raw_hex": (raw + b";").hex(), "pc_rx_monotonic_ns": received,
                  "device_sample_time": None,
                  "sample_id_source": "controller" if match[2] is not None else "pc_pairing"}
        try:
            values = [float(value) for value in match[3].split(b",")]
            if len(values) != 6 or not all(math.isfinite(value) for value in values):
                raise ValueError("expected six finite values")
        except ValueError as exc:
            self.record("arm_invalid_frame", sample_id=sample_id, error=str(exc), **fields)
            return
        if match[1] == b"P":
            fields.update(tcp_xyz_m=values[:3], tcp_abc_deg=values[3:])
        else:
            fields["joint_deg"] = values
        self.record("arm_tcp" if match[1] == b"P" else "arm_joints",
                    sample_id=sample_id, **fields)

    def start_hand(self, serial):
        self._start(self._hand_loop, serial)

    def _hand_loop(self, serial):
        index = 0
        while not self.stop.is_set():
            start = time.perf_counter()
            try:
                positions = serial.read_all_positions()
                self.record("hand_positions", index=index, axes=positions, device_sample_time=None)
                # Read less frequently than positions and spread the two queries.
                if index % 25 == 0:
                    self.record("hand_enable", value=serial.query_enable())
                elif index % 25 == 12:
                    self.record("hand_error", value=serial.read_error())
            except Exception as exc:
                self.record("hand_read_error", index=index, error=str(exc))
            index += 1
            self.stop.wait(max(0, HAND_PERIOD - (time.perf_counter() - start)))

    def stop_workers(self):
        self.stop.set()
        for worker in self.workers:
            worker.join()

    def close(self):
        self.stop_workers()
        self.output.close()


class RecordedHandSerial(OmniHandSerial):
    """Share an instance with the gesture controller, locking one request at a time."""

    def __init__(self, port, capture):
        super().__init__(port=port, verbose=True)
        self.capture = capture
        self.transaction = threading.Lock()

    def _log(self, message):
        self.capture.record("hand_serial", message=message)

    def request(self, cmd, data=b"", node_id=None, timeout=0.8, check_node=True):
        if cmd in {0x02, 0x09, 0x0D}:
            timeout = min(timeout, 0.05)
        with self.transaction:
            return super().request(cmd, data, node_id, timeout, check_node)

    def set_all_positions(self, positions, node_id=None):
        self.capture.record("hand_target", axes=positions)
        result = super().set_all_positions(positions, node_id)
        self.capture.record("hand_command_feedback", **result)
        return result
