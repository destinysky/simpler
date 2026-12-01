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
// The mailbox boundary supplies fault/STOP events; graph construction,
// scheduling, group completion and lifetime propagation are production code.
class StopEndpoint final : public WorkerEndpoint {
public:
    StopEndpoint(int rank, bool reject_stop, bool complete_on_close) :
        reject_stop_(reject_stop),
        complete_on_close_(complete_on_close) {
        caps_.worker_id = rank;
    }
    const WorkerEndpointCaps &caps() const override { return caps_; }
    void submit_progress(Ring *ring, const WorkerDispatch &dispatch) override {
        dispatch_ = dispatch;
        run_id_ = ring->slot_state(dispatch.task_slot)->run_id;
        ++submitted;
    }
    bool poll_progress(WorkerEndpointProgress &event) override {
        if (submitted == 0 || completed_) return false;
        event.dispatch = dispatch_;
        event.completion = WorkerCompletion{
            dispatch_.task_slot, dispatch_.group_index, EndpointOutcome::TASK_FAILURE,
            caps_.worker_id == 0 ? "original execution fault" : "coordinated STOP"
        };
        if (!accepted_) {
            accepted_ = true;
            event.kind = WorkerProgressKind::ACCEPTED;
        } else if (caps_.worker_id == 0 && !faulted_) {
            faulted_ = true;
            event.kind = WorkerProgressKind::FAULTED;
        } else if (stopped_.load() && (!complete_on_close_ || closing_.load())) {
            completed_ = true;
            event.kind = WorkerProgressKind::COMPLETED;
        } else return false;
        return true;
    }
    bool activate_progress(RunId) override { return true; }
    std::vector<uint8_t> control_payload(uint64_t command, const void *payload, size_t bytes, double, bool) override {
        uint64_t request[4]{};
        if (command != CTRL_OPRETRY_STOP || bytes != sizeof(request)) throw std::runtime_error("invalid STOP");
        std::memcpy(request, payload, sizeof(request));
        if (request[0] != run_id_ || request[1] != dispatch_.dispatch_id || request[2] != uint64_t(dispatch_.task_slot))
            throw std::runtime_error("STOP identity mismatch");
        ++stop_requests;
        stopped_.store(true);
        if (reject_stop_ && caps_.worker_id == 0) throw std::runtime_error("injected STOP rejection");
        return {};
    }
    void request_progress_stop() noexcept override {
        closing_.store(true);
        stopped_.store(true);
    }
    void request_peer_cancel(RunId) override { ++peer_cancels; }
    std::atomic<int> submitted{0}, stop_requests{0}, peer_cancels{0};

private:
    WorkerEndpointCaps caps_;
    WorkerDispatch dispatch_;
    RunId run_id_{INVALID_RUN_ID};
    bool reject_stop_, complete_on_close_, accepted_{false}, faulted_{false}, completed_{false};
    std::atomic<bool> stopped_{false}, closing_{false};
};

void check_retention(bool reject_stop, bool complete_on_close = false) {
    TensorMap tensors;
    Ring ring;
    Scope scope;
    ReadyQueue sub;
    NextLevelReadyQueues next;
    WorkerManager manager;
    Scheduler scheduler;
    Orchestrator orch;
    ring.init(1ULL << 20);
    auto first = std::make_unique<StopEndpoint>(0, reject_stop, complete_on_close);
    auto peer = std::make_unique<StopEndpoint>(1, reject_stop, complete_on_close);
    auto *first_ptr = first.get(), *peer_ptr = peer.get();
    manager.add_next_level_endpoint(std::move(first));
    manager.add_next_level_endpoint(std::move(peer));
    manager.start(
        &ring,
        [&](WorkerCompletion completion) {
            orch.mark_task_ended(completion.task_slot, completion.group_index);
            scheduler.worker_done(std::move(completion));
        },
        [&](WorkerDispatch dispatch) {
            orch.mark_task_accepted(dispatch.task_slot);
            scheduler.note_opretry_dispatch(dispatch);
        }
    );
    manager.set_on_fault([&](WorkerDispatch dispatch, WorkerCompletion completion) {
        scheduler.note_opretry_dispatch(dispatch);
        scheduler.worker_fault(completion);
    });
    next.reset(manager.next_level_worker_ids());
    orch.init(&tensors, &ring, &scope, &sub, &next, &manager, [&] {
        scheduler.notify_ready();
    });
    orch.set_scheduler_loop_mutex(&scheduler.loop_mutex());
    const auto run = orch.begin_run();
    orch.scope_begin();
    CallableIdentity callable;
    callable.digest.fill(1);
    CallConfig config;
    const auto a = orch.submit_next_level_group(callable, {TaskArgs{}, TaskArgs{}}, config, {0, 1});
    const auto b = orch.submit_next_level_group(callable, {TaskArgs{}, TaskArgs{}}, config, {0, 1});
    TaskArgs after_a;
    after_a.add_dep_wait(TaskHandle{run, a.task_slot});
    const auto c = orch.submit_next_level_group(callable, {after_a, after_a}, config, {0, 1});
    orch.scope_end();
    orch.close_run_submission(run);
    Scheduler::Config cfg;
    cfg.ring = &ring;
    cfg.ready_sub_queue = &sub;
    cfg.ready_next_level_queues = &next;
    cfg.manager = &manager;
    cfg.opretry_enabled = true;
    cfg.opretry_timeout_s = 0;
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
    scheduler.start(cfg);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    bool observed = false;
    while (std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard<std::mutex> lock(scheduler.loop_mutex());
            observed = reject_stop ?
                           orch.run_done(run) :
                           (first_ptr->stop_requests == 1 && peer_ptr->stop_requests == 1 &&
                            ring.slot_state(a.task_slot)->group_terminal_count.load() == (complete_on_close ? 0 : 2));
            if (observed) {
                EXPECT_EQ(first_ptr->submitted, 1);
                EXPECT_EQ(peer_ptr->submitted, 1);
                EXPECT_EQ(
                    ring.slot_state(b.task_slot)->state.load(), reject_stop ? TaskState::CONSUMED : TaskState::READY
                );
                EXPECT_EQ(
                    ring.slot_state(c.task_slot)->state.load(), reject_stop ? TaskState::CONSUMED : TaskState::PENDING
                );
                if (!reject_stop) {
                    EXPECT_FALSE(orch.run_failed(run));
                    EXPECT_EQ(first_ptr->peer_cancels, 0);
                    EXPECT_EQ(peer_ptr->peer_cancels, 0);
                    EXPECT_EQ(ring.slot_state(a.task_slot)->state.load(), TaskState::RUNNING);
                }
            }
        }
        if (observed) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(observed);
    scheduler.stop();
    EXPECT_TRUE(orch.run_done(run)) << "closing opretry left an unfinished retained graph";
    EXPECT_TRUE(orch.run_failed(run));
    EXPECT_EQ(ring.slot_state(b.task_slot)->state.load(), TaskState::CONSUMED);
    EXPECT_EQ(ring.slot_state(c.task_slot)->state.load(), TaskState::CONSUMED);
    if (orch.run_done(run)) {
        try {
            orch.wait_run(run);
            ADD_FAILURE() << "original failure was lost";
        } catch (const std::runtime_error &error) {
            EXPECT_NE(std::string(error.what()).find("original execution fault"), std::string::npos) << error.what();
        }
    }
    manager.stop();
    ring.shutdown();
}
}  // namespace

TEST(OpRetryRetentionTest, StopRetainsIndependentBAndDependentC) {
    for (bool complete_on_close : {false, true}) {
        SCOPED_TRACE(complete_on_close ? "completion during close" : "completion held before close");
        check_retention(false, complete_on_close);
    }
}
TEST(OpRetryRetentionTest, GiveUpTerminatesIndependentBAndDependentC) { check_retention(true); }
