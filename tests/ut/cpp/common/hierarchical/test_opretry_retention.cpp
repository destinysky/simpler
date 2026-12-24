/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "orchestrator.h"
#include "ring.h"
#include "scheduler.h"
#include "scope.h"
#include "tensormap.h"
#include "worker_manager.h"

namespace {
enum class Fault {
    TRANSIENT,
    PERSISTENT,
    STOP_REJECTED,
    COMMIT_REJECTED,
    NO_RETRY_CAPACITY,
    CLOSE_COMMIT,
    TERMINAL,
    RETRY_TERMINAL,
    MIXED,
    MIXED_TERMINAL_FIRST
};
enum class CloseMode { STOPPING, CONTROL_ONLY, CONTROL_ONLY_REJECTED };
// Only the endpoint is simulated; graph, run accounting and coordination are production code.
class StopEndpoint final : public WorkerEndpoint {
public:
    StopEndpoint(int rank, Fault fault, bool second_fault) :
        fault_(fault),
        second_fault_(second_fault) {
        caps_.worker_id = rank;
    }
    const WorkerEndpointCaps &caps() const override { return caps_; }
    void submit_progress(Ring *ring, const WorkerDispatch &dispatch) override {
        if (inspect_submission) inspect_submission();
        const auto &slot = *ring->slot_state(dispatch.task_slot);
        EXPECT_EQ(slot.opretry_dispatch_ids.size(), slot.group_size());
        if (!slot.opretry_dispatch_ids.empty())
            EXPECT_EQ(slot.opretry_dispatch_ids.at(dispatch.group_index), dispatch.dispatch_id);
        dispatch_ = dispatch;
        run_id_ = ring->slot_state(dispatch.task_slot)->run_id;
        if (first_slot_ == INVALID_SLOT) first_slot_ = dispatch.task_slot;
        if (second_slot_ == INVALID_SLOT && dispatch.task_slot != first_slot_) second_slot_ = dispatch.task_slot;
        const auto count = ++attempts_[dispatch.task_slot];
        fail_ = (dispatch.task_slot == first_slot_ || (second_fault_ && dispatch.task_slot == second_slot_)) &&
                (fault_ == Fault::PERSISTENT || count == 1);
        accepted_ = faulted_ = completed_ = false;
        stopped_.store(false);
        prepared_.store(false);
        ++submitted;
    }
    bool poll_progress(WorkerEndpointProgress &event) override {
        if (closing_.load()) closing_polled.store(true);
        if (submitted == 0 || completed_) return false;
        event.dispatch = dispatch_;
        event.completion = WorkerCompletion{
            dispatch_.task_slot, dispatch_.group_index,
            fail_ ? EndpointOutcome::TASK_FAILURE : EndpointOutcome::SUCCESS, fail_ ? "original execution fault" : ""
        };
        if (!accepted_) {
            accepted_ = true;
            ++accepts;
            event.kind = WorkerProgressKind::ACCEPTED;
        } else if (fault_ == Fault::TERMINAL || (fault_ == Fault::RETRY_TERMINAL && submitted == 2) ||
                   (fault_ == Fault::MIXED && caps_.worker_id == 1)) {
            completed_ = true;
            event.kind = WorkerProgressKind::COMPLETED;
            event.completion.outcome = EndpointOutcome::TASK_FAILURE;
            event.completion.error_message = "diagnostic publication failed";
        } else if (fail_ && caps_.worker_id == 0 && !faulted_) {
            faulted_ = true;
            event.kind = WorkerProgressKind::FAULTED;
        } else if (!fail_ || prepared_.load() || closing_.load()) {
            event.completion.opretry_retired = prepared_.load();
            completed_ = true;
            event.kind = WorkerProgressKind::COMPLETED;
        } else return false;
        return true;
    }
    size_t available_request_transport() override {
        return fault_ == Fault::NO_RETRY_CAPACITY && prepared_.load() ? 0 : 1;
    }
    bool activate_progress(RunId) override { return true; }
    std::vector<uint8_t> control_payload(uint64_t command, const void *payload, size_t bytes, double, bool) override {
        uint64_t request[4]{};
        if (bytes != sizeof(request)) throw std::runtime_error("invalid control size");
        std::memcpy(request, payload, sizeof(request));
        if (request[0] != run_id_ || request[1] != dispatch_.dispatch_id || request[2] != uint64_t(dispatch_.task_slot))
            throw std::runtime_error("control identity mismatch");
        if (command == CTRL_OPRETRY_STOP) {
            ++stop_requests;
            stopped_.store(true);
            if (fault_ == Fault::STOP_REJECTED && caps_.worker_id == 0)
                throw std::runtime_error("injected STOP rejection");
        } else if (command == CTRL_OPRETRY_PREPARE) {
            EXPECT_TRUE(stopped_.load());
            if (inspect_retention) inspect_retention();
            prepared_.store(true);
        } else if (command == CTRL_OPRETRY_COMMIT) {
            EXPECT_TRUE(completed_);
            EXPECT_FALSE(fail_);
            if (fault_ == Fault::COMMIT_REJECTED && caps_.worker_id == 0)
                throw std::runtime_error("injected COMMIT rejection");
            if (fault_ == Fault::CLOSE_COMMIT) {
                commit_entered.store(true);
                while (!release_commit.load())
                    std::this_thread::yield();
            }
            if (reject_commit) throw std::runtime_error("injected COMMIT rejection during close");
            ++commits;
        } else throw std::runtime_error("unexpected opretry control");
        return {};
    }
    void request_progress_stop() noexcept override { closing_.store(true); }
    std::function<void()> inspect_retention, inspect_submission;
    std::atomic<int> submitted{0}, stop_requests{0}, commits{0}, accepts{0};
    std::atomic<bool> commit_entered{false}, release_commit{false}, closing_polled{false};
    bool reject_commit{false};

private:
    WorkerEndpointCaps caps_;
    WorkerDispatch dispatch_;
    RunId run_id_{INVALID_RUN_ID};
    TaskSlot first_slot_{INVALID_SLOT}, second_slot_{INVALID_SLOT};
    std::unordered_map<TaskSlot, int> attempts_;
    Fault fault_;
    bool second_fault_, fail_{false}, accepted_{false}, faulted_{false}, completed_{false};
    std::atomic<bool> stopped_{false}, prepared_{false}, closing_{false};
};

void check_retry(Fault fault, bool single = false, bool second_fault = false, CloseMode close = CloseMode::STOPPING) {
    const bool control_only = close != CloseMode::STOPPING;
    TensorMap tensors;
    Ring ring;
    Scope scope;
    ReadyQueue sub;
    NextLevelReadyQueues next;
    WorkerManager manager;
    Scheduler scheduler;
    Orchestrator orch;
    ring.init(1ULL << 20);
    // WorkerManager polls in registration order. Exercise both orders of the same two results.
    const bool terminal_first = fault == Fault::MIXED_TERMINAL_FIRST;
    if (terminal_first) fault = Fault::MIXED;
    auto first = std::make_unique<StopEndpoint>(0, fault, second_fault);
    auto peer = std::make_unique<StopEndpoint>(1, fault, second_fault);
    auto *first_ptr = first.get(), *peer_ptr = peer.get();
    if (terminal_first) std::swap(first, peer);
    manager.add_next_level_endpoint(std::move(first));
    manager.add_next_level_endpoint(std::move(peer));
    manager.start(
        &ring,
        [&](WorkerCompletion completion) {
            scheduler.worker_done(completion);
            if (!scheduler.opretry_holds(completion.task_slot))
                orch.mark_task_ended(completion.task_slot, completion.group_index);
        },
        [&](WorkerDispatch dispatch) {
            if (!scheduler.opretry_accepted(dispatch)) orch.mark_task_accepted(dispatch.task_slot);
        }
    );
    manager.set_on_fault([&](WorkerDispatch, WorkerCompletion completion) {
        scheduler.worker_fault(completion);
    });
    next.reset(manager.next_level_worker_ids());
    orch.init(&tensors, &ring, &scope, &sub, &next, &manager, [&] {
        scheduler.notify_ready();
    });
    orch.set_scheduler_loop_mutex(&scheduler.loop_mutex());
    orch.set_opretry_enabled(true);
    const auto run = orch.begin_run();
    orch.scope_begin();
    CallableIdentity callable;
    callable.digest.fill(1);
    CallConfig config;
    const auto a = orch.submit_next_level_group(callable, {TaskArgs{}, TaskArgs{}}, config, {0, 1});
    TaskSlot b = INVALID_SLOT, c = INVALID_SLOT;
    if (!single) {
        b = orch.submit_next_level_group(callable, {TaskArgs{}, TaskArgs{}}, config, {0, 1}).task_slot;
        TaskArgs after_a;
        after_a.add_dep_wait(TaskHandle{run, a.task_slot});
        c = orch.submit_next_level_group(callable, {after_a, after_a}, config, {0, 1}).task_slot;
    }
    orch.scope_end();
    orch.close_run_submission(run);
    std::atomic<int> retained{0};
    const auto inspect = [&] {
        std::lock_guard<std::mutex> lock(scheduler.loop_mutex());
        EXPECT_FALSE(orch.run_failed(run));
        EXPECT_EQ(ring.slot_state(a.task_slot)->state.load(), TaskState::RUNNING);
        if (!single && first_ptr->submitted == 1) {
            EXPECT_EQ(ring.slot_state(b)->state.load(), TaskState::READY);
            EXPECT_EQ(ring.slot_state(c)->state.load(), TaskState::PENDING);
        }
        ++retained;
    };
    if (!second_fault) first_ptr->inspect_retention = peer_ptr->inspect_retention = inspect;
    Scheduler::Config cfg;
    cfg.ring = &ring;
    cfg.ready_sub_queue = &sub;
    cfg.ready_next_level_queues = &next;
    cfg.manager = &manager;
    cfg.opretry_enabled = true;
    cfg.run_failed_cb = [&](RunId id) {
        return orch.run_failed(id);
    };
    cfg.opretry_timeout_s = fault == Fault::NO_RETRY_CAPACITY ? 0.2 : 3;
    if (fault == Fault::RETRY_TERMINAL) cfg.opretry_retry_count = 2;
    cfg.enqueue_ready_cb = [&](TaskSlot slot) {
        orch.enqueue_ready(slot);
    };
    cfg.active_run_cb = [&] {
        return orch.dispatchable_run_id();
    };
    cfg.on_consumed_cb = [&](TaskSlot slot) {
        orch.on_consumed(slot);
    };
    cfg.on_task_failed_cb = [&](TaskSlot slot, const std::string &message) {
        orch.report_task_error(slot, message);
    };
    cfg.on_opretry_committed_cb = [&](TaskSlot task) {
        orch.mark_task_ended(task);
    };
    first_ptr->inspect_submission = peer_ptr->inspect_submission = [&] {
        EXPECT_EQ(orch.dispatchable_run_id(), run);
    };
    scheduler.start(cfg);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    if (fault == Fault::CLOSE_COMMIT) {
        while ((!first_ptr->commit_entered || !peer_ptr->commit_entered) && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        EXPECT_TRUE(first_ptr->commit_entered && peer_ptr->commit_entered);
        if (control_only) {
            scheduler.stop_dispatch_for_close();
            EXPECT_TRUE(scheduler.opretry_gave_up());
            EXPECT_FALSE(first_ptr->closing_polled || peer_ptr->closing_polled);
            {
                std::lock_guard<std::mutex> lock(scheduler.loop_mutex());
                EXPECT_EQ(ring.slot_state(a.task_slot)->state.load(), TaskState::RUNNING);
            }
            first_ptr->reject_commit = close == CloseMode::CONTROL_ONLY_REJECTED;
            first_ptr->release_commit = peer_ptr->release_commit = true;
        } else {
            std::thread closer([&] {
                scheduler.stop();
            });
            while ((!first_ptr->closing_polled || !peer_ptr->closing_polled) &&
                   std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            {
                std::lock_guard<std::mutex> lock(scheduler.loop_mutex());
                EXPECT_EQ(ring.slot_state(a.task_slot)->state.load(), TaskState::RUNNING);
            }
            first_ptr->release_commit = peer_ptr->release_commit = true;
            closer.join();
        }
    }
    while (!orch.run_done(run) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_TRUE(orch.run_done(run));
    if (control_only) EXPECT_FALSE(first_ptr->closing_polled || peer_ptr->closing_polled);
    if (orch.run_done(run)) {
        if (fault == Fault::TERMINAL || fault == Fault::MIXED || fault == Fault::RETRY_TERMINAL) {
            EXPECT_TRUE(orch.run_failed(run));
            EXPECT_THROW(orch.wait_run(run), std::runtime_error);
            EXPECT_EQ(scheduler.opretry_gave_up(), fault != Fault::TERMINAL);
            for (auto *endpoint : {first_ptr, peer_ptr}) {
                EXPECT_EQ(endpoint->submitted, fault == Fault::RETRY_TERMINAL ? 2 : 1);
                EXPECT_EQ(endpoint->commits, 0);
                if (fault != Fault::MIXED) EXPECT_EQ(endpoint->stop_requests, fault == Fault::TERMINAL ? 0 : 1);
            }
        } else if (fault != Fault::TRANSIENT) {
            EXPECT_TRUE(orch.run_failed(run));
            EXPECT_THROW(orch.wait_run(run), std::runtime_error);
            EXPECT_EQ(
                first_ptr->submitted, (fault == Fault::STOP_REJECTED || fault == Fault::NO_RETRY_CAPACITY) ? 1 : 2
            );
            EXPECT_EQ(
                peer_ptr->submitted, (fault == Fault::STOP_REJECTED || fault == Fault::NO_RETRY_CAPACITY) ? 1 : 2
            );
            EXPECT_EQ(first_ptr->commits, fault == Fault::CLOSE_COMMIT && !first_ptr->reject_commit ? 1 : 0);
        } else {
            EXPECT_FALSE(orch.run_failed(run));
            EXPECT_NO_THROW(orch.wait_run(run));
            EXPECT_EQ(first_ptr->submitted, single ? 2 : (second_fault ? 5 : 4));
            EXPECT_EQ(peer_ptr->submitted, first_ptr->submitted.load());
            EXPECT_EQ(first_ptr->commits, second_fault ? 2 : 1);
        }
        if (fault != Fault::STOP_REJECTED && fault != Fault::TERMINAL && fault != Fault::MIXED && !second_fault)
            EXPECT_EQ(retained, 2);
        if (!single) {
            EXPECT_EQ(ring.slot_state(b)->state.load(), TaskState::CONSUMED);
            EXPECT_EQ(ring.slot_state(c)->state.load(), TaskState::CONSUMED);
        }
    }
    scheduler.stop();
    manager.stop();
    if (!orch.run_done(run))
        orch.fail_run_submission(run, std::make_exception_ptr(std::runtime_error("test teardown")));
    ring.shutdown();
}
}  // namespace

TEST(OpRetryRetentionTest, TerminalFailureUsesNormalRunFailure) { check_retry(Fault::TERMINAL, true); }
TEST(OpRetryRetentionTest, TerminalFailureDuringRetryDoesNotReplay) { check_retry(Fault::RETRY_TERMINAL, true); }
TEST(OpRetryRetentionTest, MixedMemberFailuresCannotReplay) {
    check_retry(Fault::MIXED, true);
    check_retry(Fault::MIXED_TERMINAL_FIRST, true);
}
TEST(OpRetryRetentionTest, RetryContinuesIndependentBAndDependentC) { check_retry(Fault::TRANSIENT); }
TEST(OpRetryRetentionTest, PersistentFailureStopsAfterOneRetry) { check_retry(Fault::PERSISTENT); }
TEST(OpRetryRetentionTest, StopFailureTerminatesWithoutRetry) { check_retry(Fault::STOP_REJECTED); }
TEST(OpRetryRetentionTest, CommitFailureDoesNotReleaseSuccessors) { check_retry(Fault::COMMIT_REJECTED); }
TEST(OpRetryRetentionTest, DispatchTimeoutKeepsFailureForGiveUp) { check_retry(Fault::NO_RETRY_CAPACITY); }
TEST(OpRetryRetentionTest, SingleTaskKeepsRunUntilReplayCommit) { check_retry(Fault::TRANSIENT, true); }
TEST(OpRetryRetentionTest, ConsecutiveTasksCanEachRetry) { check_retry(Fault::TRANSIENT, false, true); }

TEST(OpRetryRetentionTest, CloseDuringCommitKeepsTaskUntilCoordinatorReturns) {
    check_retry(Fault::CLOSE_COMMIT);
    check_retry(Fault::CLOSE_COMMIT, /*single=*/false, /*second_fault=*/false, CloseMode::CONTROL_ONLY);
    check_retry(Fault::CLOSE_COMMIT, /*single=*/false, /*second_fault=*/false, CloseMode::CONTROL_ONLY_REJECTED);
}
