"""Measure read-only ESTUN WebSocket queries with PC send/receive timestamps."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from estun_sdk import CodroidClient, CodroidError
from estun_sdk.client import Timestamp


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"mean_ms": statistics.mean(values), "median_ms": statistics.median(values),
            "p95_ms": ordered[min(len(ordered)-1, int((len(ordered)-1)*.95))],
            "min_ms": min(values), "max_ms": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="192.168.101.100")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count must be at least 2")
    folder = ROOT / "logs"
    folder.mkdir(exist_ok=True)
    path = folder / ("estun_api_benchmark_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ") + ".jsonl")
    print(f"[LOG] {path}")
    with path.open("w", encoding="utf-8") as output:
        def record(event, **data):
            output.write(json.dumps({"event": event, **data}, ensure_ascii=False) + "\n")
            output.flush()

        record("metadata", host=args.host, port=args.port, count=args.count,
               pc_clock="unix_ns + perf_counter_ns + timezone-aware local_iso",
               controller_timestamp_meaning="raw time/timestamp field; sampling semantics unverified")
        client = CodroidClient(args.host, args.port)
        joints = (client.read_joints, client.JOINT_KEYS)
        tcp = (client.read_tcp, client.TCP_KEYS)
        try:
            client.connect()
            for mode, actions, period in [
                ("tcp_fast", [tcp], 0),
                ("joints_fast", [joints], 0),
                ("pair_fast", [joints, tcp], 0),
                ("pair_20ms", [joints, tcp], .020),
            ]:
                starts, ends, durations = [], [], []
                for sample in range(args.count):
                    start = time.perf_counter_ns()
                    starts.append(start)
                    for read, keys in actions:
                        reply = read()
                        record("query", mode=mode, sample_id=sample+1, request=reply.request,
                               sent=asdict(reply.sent), received=asdict(reply.received),
                               rtt_ms=reply.rtt_ms, raw_response=reply.raw_response,
                               controller_time=reply.controller_time)
                        reply.position(keys)
                    end = time.perf_counter_ns()
                    ends.append(end)
                    durations.append((end-start)/1e6)
                    remaining = period - (time.perf_counter_ns()-start)/1e9
                    if remaining > 0:
                        time.sleep(remaining)
                gaps = [(b-a)/1e6 for a, b in zip(starts, starts[1:])]
                result = dict(mode=mode, samples=len(starts), group_work=stats(durations),
                              start_intervals=stats(gaps),
                              effective_hz=(len(ends)-1)*1e9/(ends[-1]-ends[0]))
                record("summary", **result)
                print("[RESULT] " + json.dumps(result))
        except (Exception, KeyboardInterrupt) as exc:
            reply = exc.reply if isinstance(exc, CodroidError) else None
            record("error", time=asdict(Timestamp.now()), detail=repr(exc),
                   reply=asdict(reply) if reply is not None else None)
            print(f"[ERROR] {exc}")
            return 1
        finally:
            client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
