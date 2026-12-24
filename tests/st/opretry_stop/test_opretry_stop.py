# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 SDMA fault -> automatic stop/prepare/retry -> original A/B/C completion."""

import array
import importlib.util
import os
import re
import select
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import pytest
from simpler import OpRetryConfig, Worker
from simpler import worker as worker_mod
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import (
    CallConfig,
    ChipCallable,
    CommBufferSpec,
    CoreCallable,
    DataType,
    TaskArgs,
    TensorArgType,
)

from simpler_setup.elf_parser import extract_text_section
from simpler_setup.kernel_compiler import KernelCompiler
from simpler_setup.log_config import configure_logging
from simpler_setup.pto_isa import ensure_pto_isa_root

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNTIME = "tensormap_and_ringbuffer"
N = 128 * 128
SENTINEL = -777.0
SETUP_TIMEOUT_S = 600
RUN_TIMEOUT_S = 60
OBSERVER_INTERVAL_S = 0.05
# A positive value shorter than one native clock tick deterministically
# exhausts the STOP deadline without depending on device timing.
EXPIRED_STOP_TIMEOUT_S = 1e-12
CASES = {
    "healthy-off": 0,
    "healthy-on": 0,
    "dfx-off": 0,
    "dfx-on": 0,
    "orch-fatal": 3,
    "completion-invalid": 1,
    "completion-overflow": 2,
    "protocol-timeout": 4,
    "aiv-trap": 5,
    "persistent": 1,
    "give-up": 1,
}
# Fault modes are transient on both ranks unless the case requests persistence.
TRANSIENT_FAULT = 1 << 8


def build_callable(directory):
    compiler = KernelCompiler("a5")
    demo = ROOT / "examples/a5/tensormap_and_ringbuffer/sdma_async_completion_demo/kernels/aiv"
    includes = compiler.get_orchestration_include_dirs(RUNTIME)
    children = []
    for func_id, source, signature in (
        (0, demo / "kernel_sdma_tget_async.cpp", [D.IN, D.OUT, D.IN]),
        (1, directory / "kernels/peer_gate.cpp", [D.IN, D.OUT, D.INOUT, D.IN, D.IN, D.IN]),
        (2, demo / "kernel_consumer.cpp", [D.IN, D.OUT, D.IN]),
    ):
        binary = compiler.compile_incore(
            str(source), core_type="aiv", pto_isa_root=ensure_pto_isa_root(), extra_include_dirs=includes
        )
        children.append((func_id, CoreCallable.build(signature=signature, binary=extract_text_section(binary))))
    return ChipCallable.build(
        signature=[D.IN, D.OUT, D.OUT, D.OUT, D.OUT, D.IN, D.IN, D.IN, D.IN],
        func_name="aicpu_orchestration_entry",
        binary=compiler.compile_orchestration(RUNTIME, str(directory / "kernels/orchestration.cpp")),
        children=children,
    )


def wait_until(predicate, timeout, description):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(OBSERVER_INTERVAL_S)


def discard_session(session_id):
    # This is test isolation after assertions, never evidence of a successful STOP.
    source = ROOT / "tests/st/worker/comm_domain/failed_notify/test_failed_notify.py"
    spec = importlib.util.spec_from_file_location("opretry_session_cleanup", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.discard_probe_session(session_id)


@pytest.mark.platforms(["a5"])
@pytest.mark.runtime(RUNTIME)
@pytest.mark.device_count(2)
@pytest.mark.manual
@pytest.mark.sdma(worker_workspace=False)
@pytest.mark.timeout(900)
@pytest.mark.parametrize("case", CASES)
def test_a5_opretry_stop(st_device_ids, tmp_path, case):
    fault = "completion-invalid" if case in ("persistent", "give-up") else case
    log = tmp_path / "probe.log"
    ready = tmp_path / "probe.ready"
    env = dict(os.environ)
    # Keep the production ordering: scheduler < op execution < stream wait.
    env["SIMPLER_SCHEDULER_TIMEOUT_MS"] = "3000"
    env["SIMPLER_STREAM_SYNC_TIMEOUT_MS"] = "40000"
    env["SIMPLER_OP_EXECUTE_TIMEOUT_US"] = "30000000"
    if case.startswith("dfx-"):
        # Let the standalone probe import the mainline joined-launch test helpers.
        env["PYTHONPATH"] = os.pathsep.join((str(ROOT), env.get("PYTHONPATH", "")))
    if fault == "aiv-trap":
        # Keep the software watchdog behind the injected hardware exception.
        env["SIMPLER_SCHEDULER_TIMEOUT_MS"] = "20000"
        cann_logs = tmp_path / "ascend"
        cann_logs.mkdir()
        env["ASCEND_PROCESS_LOG_PATH"] = str(cann_logs)
        env["ASCEND_GLOBAL_LOG_LEVEL"] = "3"
    with log.open("w") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--probe",
                case,
                ",".join(map(str, st_device_ids[:2])),
                str(tmp_path),
            ],
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            cwd=ROOT,
        )
        try:
            wait_until(lambda: ready.exists() or process.poll() is not None, SETUP_TIMEOUT_S, "compile/init timed out")
            code = process.wait(timeout=RUN_TIMEOUT_S + 90)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            discard_session(process.pid)
            print(log.read_text(errors="replace"), flush=True)
    evidence = log.read_text(errors="replace")
    if case.startswith("dfx-"):
        evidence += "\n".join(path.read_text(errors="replace") for path in tmp_path.glob("host.*.log"))
    if fault == "aiv-trap":
        # RTS may expose the vector exception in a plog instead of stdout.
        # Codes here classify test evidence, never production retry eligibility.
        fault_pattern = r"\b5070(?:15|35|36)\b|(?i:aivector error exception|vector core (?:trap )?exception)"
        diagnostics = (
            evidence
            + "\n"
            + "\n".join(path.read_text(errors="replace") for path in cann_logs.rglob("*.log") if path.is_file())
        )
        faults = [line for line in diagnostics.splitlines() if re.search(fault_pattern, line)]
        print("\n".join(f"[OPRETRY_TEST] AIV_EXCEPTION {line}" for line in faults), flush=True)
        assert faults, "no RTS AIV/AI Core execution exception; a software timeout alone is insufficient"
    assert code == 0, evidence
    assert f"[OPRETRY_TEST] PASS case={case}" in evidence
    if fault != "aiv-trap":
        assert "507014" not in evidence
    if case.startswith("dfx-"):
        for phase in ("joined", "sdma"):
            assert evidence.count(f"[OPRETRY_TEST] DFX_INJECTED rank=0 phase={phase}") == 1
        assert "[OPRETRY_TEST] JOINED_DFX_PASS" in evidence
        assert "[OPRETRY_TEST] NEXT_RUN_PASSED" in evidence
        assert not re.search(r"\[OPRETRY\] (?:FAULT|STOP_|GROUP_|RETRY_|GIVE_UP)", evidence)
    elif case.startswith("healthy"):
        assert "[OPRETRY] FAULT" not in evidence
    else:
        assert "[OPRETRY] FAULT" in evidence
        if case in ("give-up", "persistent"):
            assert "[OPRETRY] GIVE_UP" in evidence
            assert "RETRY_COMMIT" not in evidence
            assert evidence.count("[OPRETRY] RETRY_DISPATCH") == (1 if case == "persistent" else 0)
            assert "[OPRETRY_TEST] BC_NOT_DISPATCHED" in evidence
        else:
            assert "GROUP_STOP_SUCCEEDED" in evidence
            assert "GROUP_PREPARE_SUCCEEDED" in evidence
            assert evidence.count("[OPRETRY] RETRY_DISPATCH") == 1
            assert evidence.count("[OPRETRY] RETRY_COMMIT") == 1
            assert "[OPRETRY_TEST] ORIGINAL_GRAPH_CONTINUED" in evidence
        expected_status = {
            "orch-fatal": -9,
            "completion-invalid": -101,
            "completion-overflow": -102,
            "protocol-timeout": -100,
        }.get(fault)
        if expected_status is not None:
            assert re.search(
                rf"(?:runtime_status=|native execution verdict failed with code ){expected_status}\b", evidence
            )


def init_with_dfx_failure(worker, devices, directory):
    # Each forked child flushes joined A, joined B, then SDMA A. Only fail A in each pair.
    flush = worker_mod._flush_host_log_or_warn
    phases = iter(("joined", None, "sdma"))

    def flush_task(context):
        flushed = flush(context)
        if not flushed or not context.endswith(": task completion"):
            return flushed
        phase = next(phases, None)
        if phase is None:
            return flushed
        peer_done = directory / f"{phase}.peer.flushed"
        if context == f"chip_process dev={devices[1]}: task completion":
            peer_done.touch()
        if context == f"chip_process dev={devices[0]}: task completion":
            wait_until(peer_done.exists, RUN_TIMEOUT_S, f"rank 1 did not finish {phase} capture")
            print(f"[OPRETRY_TEST] DFX_INJECTED rank=0 phase={phase}", flush=True)
            return False
        return flushed

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(worker_mod, "_flush_host_log_or_warn", flush_task)
        worker.init()
    assert min(worker._chip_run_resource_set_counts) >= 2, "test requires two concurrent run slots per chip"


def run_joined_dfx(worker, devices, directory):
    # A shared SDMA workspace fences early launch. Prove a real join before allocating it.
    from _task_interface import _set_host_log_directory  # noqa: PLC0415

    from tests.st.a5.tensormap_and_ringbuffer import test_dfx_joined_launch_attribution as joined  # noqa: PLC0415

    _set_host_log_directory(str(directory))
    vector = worker.register(joined.TestDfxJoinedLaunchAttribution().build_callable("a5")["vector"])
    init_with_dfx_failure(worker, devices, directory)
    trace = joined._ChildTrace(worker)
    outputs = []

    def make_graph(label, value):
        config = CallConfig()
        config.enable_chip_swimlane = joined._SWIMLANE_TASK_TIMING
        config.output_prefix = str(directory / label)
        tasks = []
        for rank in range(2):
            args = TaskArgs()
            for initial in (value + rank, value + 1):
                buf = worker.create_buffer(joined.SIZE * 4)
                buf.shm.buf[:] = array.array("f", [initial] * joined.SIZE).tobytes()
                args.add_tensor(buf.tensor((joined.SIZE,), DataType.FLOAT32), TensorArgType.INPUT)
            out = worker.create_buffer(joined.SIZE * 4)
            args.add_tensor(out.tensor((joined.SIZE,), DataType.FLOAT32), TensorArgType.OUTPUT_EXISTING)
            args.add_scalar(joined._SPIN_ITERS)
            tasks.append(args)
            outputs.append((out, joined._golden(value + rank, value + 1)))

        def graph(orch, *_):
            for rank, args in enumerate(tasks):
                orch.submit_next_level(vector, args, config, worker=rank)

        return graph

    graph_a, graph_b = (make_graph(label, value) for label, value in zip("AB", joined._PAIR_INPUT_VALUES))
    first = worker.submit(graph_a)
    second = worker.submit(graph_b)
    run_ids = (first._run_id, second._run_id)
    with pytest.raises(RuntimeError, match="diagnostic Host log flush failed"):
        first.wait(timeout=RUN_TIMEOUT_S)
    second.wait(timeout=RUN_TIMEOUT_S)
    assert first.finalized and second.finalized
    for out, expected in outputs:
        assert bytes(out.shm.buf) == array.array("f", [expected] * joined.SIZE).tobytes()

    # The real flush precedes the injected error. Match each receipt to this rank's A -> B.
    spans = trace.spans()
    for rank in range(2):
        pid = worker._chip_pids[rank]
        pair = []
        for label, run_id in zip("AB", run_ids):
            (path,) = (directory / label / f"rank{rank}").rglob("dispatch_identity.json")
            identity = joined._read_sidecar(path)
            assert (identity["host_pid"], identity["run_id"]) == (pid, run_id)
            pair.append(identity["endpoint_dispatch_id"])
        records = joined._join_records(spans, pid)
        assert tuple(pair) in joined._established_pairs(records), (rank, pid, pair, records)
        print(
            f"[OPRETRY_TEST] JOIN_PROVED rank={rank} pid={pid} A={pair[0]} B={pair[1]} observed=1 unfired=1 rc=0",
            flush=True,
        )
    print("[OPRETRY_TEST] JOINED_DFX_PASS", flush=True)


def run_probe(case, devices, directory):  # noqa: PLR0912, PLR0915
    configure_logging("timing")
    dfx = case.startswith("dfx-")
    labels = "AB" if dfx else "ABC"
    options = (
        {}
        if case in ("healthy-off", "dfx-off")
        else {"opretry": OpRetryConfig(timeout_s=EXPIRED_STOP_TIMEOUT_S if case == "give-up" else 30.0)}
    )
    if dfx:
        options["collect_across_runs"] = True
    worker = Worker(level=3, platform="a5", runtime=RUNTIME, device_ids=devices, num_sub_workers=1, **options)
    handle = worker.register(build_callable(HERE))
    read_fd, write_fd = os.pipe()

    def build_gate(_args):
        assert select.select([read_fd], [], [], RUN_TIMEOUT_S)[0], "graph construction gate timed out"
        assert os.read(read_fd, 1) == b"G"

    gate_handle = worker.register(build_gate)
    if dfx:
        run_joined_dfx(worker, devices, directory)
    else:
        worker.init()
    keepalive, tensors, hosts = [], {}, {}

    def allocate(rank, count, dtype, initial):
        target = worker.device_memory(worker_id=rank).malloc(count * 4)
        staging = worker.create_buffer(count * 4)
        staging.shm.buf[:] = array.array("f" if dtype == DataType.FLOAT32 else "I", [initial] * count).tobytes()
        worker.copy_to(target, staging)
        keepalive.extend((target, staging))
        return target

    for rank in range(2):
        for label in labels:
            for field, count, dtype, initial in (
                ("fetch", N, DataType.FLOAT32, SENTINEL),
                ("token", 1, DataType.FLOAT32, SENTINEL),
                ("result", N, DataType.FLOAT32, SENTINEL),
                ("evidence", 16, DataType.UINT32, 0),
            ):
                tensors[rank, label, field] = allocate(rank, count, dtype, initial)
                hosts[rank, label, field] = worker.create_buffer(count * 4)
    domain_holder, submitted = [], []

    def initialize_domain(orch, *_):
        domain = orch.allocate_domain(
            workspace_engines=("sdma",),
            name="opretry_stop",
            workers=[0, 1],
            window_size=4 * 1024 * 1024,
            buffers=[CommBufferSpec("source", "float32", N, N * 4)]
            + [CommBufferSpec(f"signal_{label}", "uint32", 32, 128) for label in labels],
            retain_after_run=dfx,
        )
        domain_holder.append(domain)
        for rank in range(2):
            orch.copy_to_domain(domain, rank, array.array("f", [100.0 + rank] * N).tobytes(), buffer="source")
            for label in labels:
                orch.copy_to_domain(domain, rank, bytes(128), buffer=f"signal_{label}")
        return domain

    def graph(orch, _args, config, tasks_to_submit="ABC"):
        try:
            domain_scope = nullcontext(domain_holder[0]) if dfx else initialize_domain(orch)
            with domain_scope as domain:
                gate_buffer = orch.alloc((1,), DataType.UINT32)
                if "A" in tasks_to_submit:
                    gate_args = TaskArgs()
                    gate_args.add_tensor(gate_buffer.tensor((1,), DataType.UINT32), TensorArgType.OUTPUT)
                    orch.submit_sub(gate_handle, gate_args)
                tasks = {}
                for label in tasks_to_submit:
                    group = []
                    for rank in range(2):
                        args = TaskArgs()
                        args.add_tensor(
                            domain[rank].buffers["source"].tensor((N,), DataType.FLOAT32), TensorArgType.INPUT
                        )
                        for field, count, dtype in (
                            ("fetch", N, DataType.FLOAT32),
                            ("token", 1, DataType.FLOAT32),
                            ("result", N, DataType.FLOAT32),
                            ("evidence", 16, DataType.UINT32),
                        ):
                            args.add_tensor(
                                tensors[rank, label, field].tensor((count,), dtype), TensorArgType.OUTPUT_EXISTING
                            )
                        args.add_tensor(
                            domain[rank].buffers[f"signal_{label}"].tensor((32,), DataType.UINT32), TensorArgType.INPUT
                        )
                        args.add_tensor(gate_buffer.tensor((1,), DataType.UINT32), TensorArgType.INPUT)
                        args.add_scalar(domain[rank].device_ctx)
                        args.add_scalar(
                            (CASES[case] | (0 if case in ("persistent", "give-up") else TRANSIENT_FAULT))
                            if label == "A" and CASES[case]
                            else 0
                        )
                        if label == "C":
                            args.add_dep_wait(tasks["A"])
                        group.append(args)
                    if dfx and label == "B":
                        # Only per-chip submissions can stage behind an active run.
                        for rank, args in enumerate(group):
                            orch.submit_next_level(handle, args, config, worker=rank)
                    else:
                        tasks[label] = orch.submit_next_level_group(handle, group, config, workers=[0, 1])
                    submitted.append(label)
        finally:
            if not dfx:
                os.write(write_fd, b"G")

    config = CallConfig()
    if dfx:
        # A run that allocates a domain must drain before another can be admitted.
        worker.run(initialize_domain)
        config.enable_chip_swimlane = 1
        config.output_prefix = str(directory / "capture")
        first = worker.submit(lambda orch, args, _: graph(orch, args, config, "A"))
        try:
            run = worker.submit(lambda orch, args, cfg: graph(orch, args, cfg, "B"))
            second_id = run._run_id
            assert not first.done
        finally:
            os.write(write_fd, b"G")
        with pytest.raises(RuntimeError, match="diagnostic Host log flush failed"):
            first.wait(timeout=RUN_TIMEOUT_S)
        assert first.finalized
    else:
        run = worker.submit(graph, config=config)
    assert submitted == list(labels)
    (directory / "probe.ready").touch()
    log = directory / (f"host.{os.getpid()}.log" if dfx else "probe.log")
    if case in ("give-up", "persistent"):
        with pytest.raises(RuntimeError):
            run.wait(timeout=RUN_TIMEOUT_S)
        assert run.done
        worker._close_framework()
        evidence = log.read_text(errors="replace")
        failed = re.search(r"\[OPRETRY\] FAULT task_slot=(\d+)", evidence)
        assert failed is not None
        dispatches = [line for line in evidence.splitlines() if "name=node.dispatch " in line]
        members = [line for line in dispatches if re.search(rf"\btask_slot={failed.group(1)}\b", line)]
        assert len(members) == (4 if case == "persistent" else 2)
        callable_hash = re.search(r"\bhid=(\w+)", members[0]).group(1)
        chip_dispatches = [line for line in dispatches if re.search(rf"\bhid={callable_hash}\b", line)]
        assert len(chip_dispatches) == len(members), "B/C dispatched despite failed A"
        print("[OPRETRY_TEST] BC_NOT_DISPATCHED", flush=True)
    else:
        run.wait(timeout=RUN_TIMEOUT_S)
        for rank in range(2):
            for label in labels:
                for field in ("fetch", "result", "evidence"):
                    target, host = tensors[rank, label, field], hosts[rank, label, field]
                    worker.copy_from(host, target)
                    values = array.array("I" if field == "evidence" else "f")
                    values.frombytes(bytes(host.shm.buf))
                    if field == "fetch":
                        assert all(value == 101.0 - rank for value in values)
                    elif field == "result":
                        assert all(value == 102.0 - rank for value in values)
                    else:
                        expected = 2 if label == "A" and CASES[case] else 1
                        assert values[0] == expected and values[3] == 0, (rank, label, list(values))
                        print(f"[OPRETRY_TEST] DEVICE rank={rank} task={label} attempts={values[0]}", flush=True)
        if dfx:
            assert run.finalized
            assert worker_mod._flush_host_log_or_warn("opretry test dispatch evidence")
            dispatches = [
                line
                for line in log.read_text(errors="replace").splitlines()
                if "name=node.dispatch " in line and f" run_id={second_id} " in line and "prepare_only=1" in line
            ]
            assert sorted(int(re.search(r"\bworker_id=(\d+)", line)[1]) for line in dispatches) == [0, 1], dispatches
            print("[OPRETRY_TEST] NEXT_RUN_PASSED prepared=2 A=1 B=1", flush=True)
        elif not case.startswith("healthy"):
            evidence = log.read_text(errors="replace")
            lines = evidence.splitlines()
            commit = next(index for index, line in enumerate(lines) if "[OPRETRY] RETRY_COMMIT" in line)
            first = next(line for line in lines if "[OPRETRY] FAULT" in line)
            slot = re.search(r"task_slot=(\d+)", first).group(1)
            dispatches = [(index, line) for index, line in enumerate(lines) if "name=node.dispatch " in line]
            members = [(index, line) for index, line in dispatches if re.search(rf"\btask_slot={slot}\b", line)]
            assert len(members) == 4, "expected original and retry group dispatches"
            callable_hash = re.search(r"\bhid=(\w+)", members[0][1]).group(1)
            successors = [
                (index, line)
                for index, line in dispatches
                if re.search(rf"\bhid={callable_hash}\b", line) and not re.search(rf"\btask_slot={slot}\b", line)
            ]
            assert len(successors) == 4 and all(index > commit for index, _ in successors)
            print("[OPRETRY_TEST] ORIGINAL_GRAPH_CONTINUED A=2 B=1 C=1", flush=True)
        worker.close()
    print("[OPRETRY_TEST] CLEANUP_CONFIRMED", flush=True)

    print(f"[OPRETRY_TEST] PASS case={case}", flush=True)


if __name__ == "__main__":
    assert sys.argv[1] == "--probe"
    run_probe(sys.argv[2], list(map(int, sys.argv[3].split(","))), Path(sys.argv[4]))
    # Native child teardown has completed. Retained Python graph owners must
    # not re-enter the deliberately closed native allocator during test exit.
    os._exit(0)
