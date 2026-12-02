# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 SDMA fault -> coordinated stop, optional in-place preparation and retained A/B/C."""

import array
import importlib.util
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest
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

from simpler import OpRetryConfig, Worker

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
    "orch-fatal": 3,
    "completion-invalid": 1,
    "completion-overflow": 2,
    "protocol-timeout": 4,
    "give-up": 1,
    "aiv-trap": 5,
    "prepare-orch-fatal": 3,
    "prepare-completion-invalid": 1,
    "prepare-protocol-timeout": 4,
    "prepare-aiv-trap": 5,
}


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
    fault = case.removeprefix("prepare-")
    log = tmp_path / "probe.log"
    ready = tmp_path / "probe.ready"
    env = dict(os.environ)
    # Keep the production ordering: scheduler < op execution < stream wait.
    env["SIMPLER_SCHEDULER_TIMEOUT_MS"] = "3000"
    env["SIMPLER_STREAM_SYNC_TIMEOUT_MS"] = "40000"
    env["SIMPLER_OP_EXECUTE_TIMEOUT_US"] = "30000000"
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
    if case.startswith("healthy"):
        assert "[OPRETRY] FAULT" not in evidence
    else:
        assert "[OPRETRY] FAULT" in evidence
        if fault == "aiv-trap":
            assert "AIV_TRAP_OUTCOME=" in evidence
            assert "BC_NOT_DISPATCHED" in evidence
        else:
            assert ("GROUP_STOP_FAILED" if case == "give-up" else "GROUP_STOP_SUCCEEDED") in evidence
    expected_status = {
        "orch-fatal": -9,
        "completion-invalid": -101,
        "completion-overflow": -102,
        "protocol-timeout": -100,
    }.get(fault)
    if case.startswith("prepare-"):
        if fault == "aiv-trap":
            assert "[OPRETRY_TEST] AIV_PREPARE_OUTCOME=PREPARED" in evidence
        assert "GROUP_PREPARE_SUCCEEDED" in evidence
        assert "[OPRETRY_TEST] PREPARE_DUPLICATE_REJECTED" in evidence
        assert "[OPRETRY_TEST] PREPARE_RETAINED_PASS" in evidence
    elif case == "give-up":
        assert "[OPRETRY_TEST] PREPARE_WITHOUT_STOP_REJECTED" in evidence
    if expected_status is not None:
        assert re.search(
            rf"(?:runtime_status=|native execution verdict failed with code ){expected_status}\b", evidence
        ), "the requested device fault was not reported"


def run_probe(case, devices, directory):  # noqa: PLR0912, PLR0915
    fault = case.removeprefix("prepare-")
    configure_logging("timing" if fault == "aiv-trap" else "warning")
    options = (
        {}
        if case == "healthy-off"
        else {"opretry": OpRetryConfig(timeout_s=EXPIRED_STOP_TIMEOUT_S if case == "give-up" else 30.0)}
    )
    worker = Worker(level=3, platform="a5", runtime=RUNTIME, device_ids=devices, num_sub_workers=1, **options)
    handle = worker.register(build_callable(HERE))
    read_fd, write_fd = os.pipe()

    def build_gate(_args):
        assert select.select([read_fd], [], [], RUN_TIMEOUT_S)[0], "graph construction gate timed out"
        assert os.read(read_fd, 1) == b"G"

    gate_handle = worker.register(build_gate)
    worker.init()
    keepalive, tensors, hosts = [], {}, {}

    def allocate(rank, count, dtype, initial):
        target = worker.alloc_child_tensor(rank, (count,), dtype)
        staging = worker.create_buffer(count * 4)
        staging.shm.buf[:] = array.array("f" if dtype == DataType.FLOAT32 else "I", [initial] * count).tobytes()
        worker.copy_to(target, staging)
        keepalive.extend((target, staging))
        return target

    for rank in range(2):
        for label in "ABC":
            for field, count, dtype, initial in (
                ("fetch", N, DataType.FLOAT32, SENTINEL),
                ("token", 1, DataType.FLOAT32, SENTINEL),
                ("result", N, DataType.FLOAT32, SENTINEL),
                ("evidence", 16, DataType.UINT32, 0),
            ):
                tensors[rank, label, field] = allocate(rank, count, dtype, initial)
                hosts[rank, label, field] = worker.create_buffer(count * 4)
    domain_holder, submitted = [], []

    def graph(orch, _args, config):
        try:
            with orch.allocate_domain(
                workspace_engines=("sdma",),
                name="opretry_stop",
                workers=[0, 1],
                window_size=4 * 1024 * 1024,
                buffers=[CommBufferSpec("source", "float32", N, N * 4)]
                + [CommBufferSpec(f"signal_{label}", "uint32", 32, 128) for label in "ABC"],
            ) as domain:
                domain_holder.append(domain)
                for rank in range(2):
                    orch.copy_to_domain(domain, rank, array.array("f", [100.0 + rank] * N).tobytes(), buffer="source")
                    for label in "ABC":
                        orch.copy_to_domain(domain, rank, bytes(128), buffer=f"signal_{label}")
                gate_buffer = orch.alloc((1,), DataType.UINT32)
                gate_args = TaskArgs()
                gate_args.add_tensor(gate_buffer.tensor((1,), DataType.UINT32), TensorArgType.OUTPUT)
                orch.submit_sub(gate_handle, gate_args)
                tasks = {}
                for label in "ABC":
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
                        args.add_scalar(CASES[case] if label == "A" else 0)
                        if label == "C":
                            args.add_dep_wait(tasks["A"])
                        group.append(args)
                    tasks[label] = orch.submit_next_level_group(handle, group, config, workers=[0, 1])
                    submitted.append(label)
        finally:
            os.write(write_fd, b"G")

    config = CallConfig()
    # Keep orchestration and scheduling on distinct AICPU threads while the
    # orchestration-fatal case waits for the gate's output.
    config.aicpu_thread_num = 2
    run = worker.submit(graph, config=config)
    assert submitted == ["A", "B", "C"]
    (directory / "probe.ready").touch()
    log = directory / "probe.log"
    if case.startswith("healthy"):
        run.wait(timeout=RUN_TIMEOUT_S)
    elif case == "give-up":
        wait_until(
            lambda: "GROUP_STOP_FAILED" in log.read_text(errors="replace"), RUN_TIMEOUT_S, "GIVE_UP not reported"
        )
        wait_until(lambda: run.done, RUN_TIMEOUT_S, "GIVE_UP stranded the run")
        print("[OPRETRY_TEST] GIVE_UP_TERMINAL", flush=True)
        with pytest.raises(RuntimeError, match="opretry preparation requires a confirmed group stop"):
            worker._prepare_opretry()
        print("[OPRETRY_TEST] PREPARE_WITHOUT_STOP_REJECTED", flush=True)
    elif fault == "aiv-trap":
        # Never D2H-read an execution whose stop was not proved. Host dispatch
        # traces remain observable even when RTS refuses all device control.
        wait_until(
            lambda: re.search(r"GROUP_STOP_(?:SUCCEEDED|FAILED)\b", log.read_text(errors="replace")),
            RUN_TIMEOUT_S,
            "AIV trap produced no coordinated STOP result",
        )
        stopped = "GROUP_STOP_SUCCEEDED" in log.read_text(errors="replace")
        if stopped:
            assert not run.done, "STOP incorrectly terminated the retained graph"
            assert domain_holder[0] in run._resources.pending_release_domains
        else:
            wait_until(lambda: run.done, RUN_TIMEOUT_S, "AIV trap GIVE_UP stranded the run")
        print(f"[OPRETRY_TEST] AIV_TRAP_OUTCOME={'RETAINED' if stopped else 'GIVE_UP'}", flush=True)
    else:
        wait_until(
            lambda: "GROUP_STOP_SUCCEEDED" in log.read_text(errors="replace"),
            RUN_TIMEOUT_S,
            "group STOP failed or timed out",
        )
        assert not run.done, "STOP incorrectly terminated the retained graph"
        assert domain_holder[0] in run._resources.pending_release_domains, (
            "retained run lost its communication domain owner"
        )
        print("[OPRETRY_TEST] RETAINED_RUN domains=1 submitted=ABC", flush=True)

    def verify_outputs():
        for rank in range(2):
            for label in "ABC":
                for field in ("fetch", "result", "evidence"):
                    target, host = tensors[rank, label, field], hosts[rank, label, field]
                    # Read-only test observation after full completion or group
                    # STOP proof. Bypass Python's deliberate active-run refusal;
                    # this does not reopen admission or supply a stop proof.
                    worker._worker.copy_from(rank, host.to_descriptor(), target.to_descriptor(), host.nbytes, 0, 0)
                    values = array.array("I" if field == "evidence" else "f")
                    values.frombytes(bytes(host.shm.buf))
                    if case.startswith("healthy"):
                        if field == "fetch":
                            assert all(v == 101.0 - rank for v in values)
                        elif field == "result":
                            assert all(v == 102.0 - rank for v in values)
                        else:
                            assert values[0] == 1 and values[3] == 0
                    elif label != "A":
                        assert all(v == (0 if field == "evidence" else SENTINEL) for v in values), (rank, label, field)
                    elif field == "fetch":
                        assert all(v == 101.0 - rank for v in values), "A did not finish real SDMA before fault"
                    elif field == "result":
                        assert all(v == SENTINEL for v in values), "A consumer ran past the failed protocol gate"
                    else:
                        assert values[0] == 1 and values[3] == 0
                        if rank == 0:
                            assert values[2] == CASES[case], "wrong device fault branch executed"
                        print(f"[OPRETRY_TEST] DEVICE rank={rank} record={list(values)}", flush=True)
                        if rank == 1:
                            assert values[1] == 1, "peer never registered its wait"
                print(f"[OPRETRY_TEST] EVIDENCE rank={rank} task={label} verified=1", flush=True)

    if fault not in ("give-up", "aiv-trap"):
        verify_outputs()
    if case == "prepare-aiv-trap" and not stopped:
        with pytest.raises(RuntimeError, match="opretry preparation requires a confirmed group stop"):
            worker._prepare_opretry()
        print("[OPRETRY_TEST] AIV_PREPARE_OUTCOME=STOP_FAILED", flush=True)
    elif case.startswith("prepare-"):
        domain = domain_holder[0]

        def domain_bindings():
            # These are retained host bindings, not a snapshot of HCCL's private resources.
            return domain.allocation_id, tuple(
                (
                    context.device_ctx,
                    context.local_window_base,
                    context.actual_window_size,
                    tuple((name, buffer.base) for name, buffer in context.buffers.items()),
                )
                for context in domain.contexts.values()
            )

        before = domain_bindings()
        prepared = worker._prepare_opretry()
        if fault != "aiv-trap":
            assert prepared, "group SDMA preparation failed"
        with pytest.raises(RuntimeError, match="opretry preparation requires a confirmed group stop"):
            worker._prepare_opretry()
        print("[OPRETRY_TEST] PREPARE_DUPLICATE_REJECTED", flush=True)
        assert not run.done, "preparation incorrectly terminated the retained graph"
        assert domain in run._resources.pending_release_domains and not domain.freed
        assert domain_bindings() == before, "preparation changed retained domain bindings"
        if fault != "aiv-trap":
            verify_outputs()
        if prepared:
            print(f"[OPRETRY_TEST] PREPARE_RETAINED_PASS case={case} bindings={before}", flush=True)
        if fault == "aiv-trap":
            # The strict preparation verdict follows terminal cleanup.
            print(f"[OPRETRY_TEST] AIV_PREPARE_OUTCOME={'PREPARED' if prepared else 'PREPARE_FAILED'}", flush=True)

    if case.startswith("healthy"):
        worker.close()
    else:
        # Abandon the retained run through the framework. Its references stay
        # pinned until whole-tree teardown, without per-run domain RPCs after
        # the native transports close. Cleanup failures still fail this probe.
        worker._abandon_unsettled_run(run, f"opretry probe gives up after assertions: {case}")
        worker._close_framework()
    print("[OPRETRY_TEST] CLEANUP_CONFIRMED", flush=True)
    if fault == "aiv-trap":
        # A's slot comes from the actual fault, not an assumed ring index.
        # Its callable hash distinguishes chip groups from the host build gate.
        text = log.read_text(errors="replace")
        failed_slot = re.search(r"\[OPRETRY\] FAULT task_slot=(\d+)", text)
        assert failed_slot is not None, "AIV exception did not reach Scheduler"
        slot = failed_slot.group(1)
        dispatches = [line for line in text.splitlines() if "name=node.dispatch " in line]
        members = [line for line in dispatches if re.search(rf"\btask_slot={slot}\b", line)]
        assert len(members) == 2, "missing original group dispatch evidence"
        assert {re.search(r"\bgroup_index=(\d+)", line).group(1) for line in members} == {"0", "1"}
        callable_hash = re.search(r"\bhid=(\w+)", members[0]).group(1)
        chip_dispatches = [line for line in dispatches if re.search(rf"\bhid={callable_hash}\b", line)]
        assert len(chip_dispatches) == 2, "B/C or an unrequested retry was dispatched"
        print("[OPRETRY_TEST] BC_NOT_DISPATCHED members=0,1", flush=True)
    if case == "prepare-aiv-trap":
        assert stopped, "AIV preparation failed: STOP_FAILED"
        assert prepared, "AIV preparation failed: PREPARE_FAILED"
    print(f"[OPRETRY_TEST] PASS case={case}", flush=True)


if __name__ == "__main__":
    assert sys.argv[1] == "--probe"
    run_probe(sys.argv[2], list(map(int, sys.argv[3].split(","))), Path(sys.argv[4]))
    # Native child teardown has completed. Retained Python graph owners must
    # not re-enter the deliberately closed native allocator during test exit.
    os._exit(0)
