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

#include "scheduler.h"
#include "host_log.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/host_span_names.h"
#include "common/host_span_scope.h"
#include "ring.h"
#include "types.h"
#include "worker_manager.h"

namespace {

bool is_failure(EndpointOutcome outcome) {
    return outcome == EndpointOutcome::TASK_FAILURE || outcome == EndpointOutcome::ENDPOINT_FAILURE;
}

bool is_terminal_group_state(GroupMemberState state) {
    return state == GroupMemberState::SUCCESS || state == GroupMemberState::FAILED ||
           state == GroupMemberState::SKIPPED;
}

struct PreparedGroupVectors {
    std::vector<GroupMemberState> member_states;
    std::vector<EndpointOutcome> member_outcomes;
    int32_t terminal_count{0};

    bool replaces_existing() const noexcept { return !member_states.empty(); }
};

PreparedGroupVectors
prepare_group_vectors_locked(const TaskSlotState &state, int32_t group_size, GroupMemberState initial_member_state) {
    const size_t size = static_cast<size_t>(group_size);
    if (state.group_member_states.size() == size && state.group_member_outcomes.size() == size) return {};

    // Prepare both allocations before changing either shared vector. Dispatch
    // does this while the slot is still READY, so even a second-allocation
    // failure leaves cancellation free to claim and reclaim the slot. A
    // completion-side invariant repair also preserves live/terminal members;
    // resetting them could consume a failed group while a peer still runs.
    PreparedGroupVectors prepared;
    prepared.member_states.assign(size, initial_member_state);
    prepared.member_outcomes.assign(size, EndpointOutcome::SKIPPED);
    std::copy_n(
        state.group_member_states.begin(), std::min(size, state.group_member_states.size()),
        prepared.member_states.begin()
    );
    std::copy_n(
        state.group_member_outcomes.begin(), std::min(size, state.group_member_outcomes.size()),
        prepared.member_outcomes.begin()
    );
    prepared.terminal_count = static_cast<int32_t>(
        std::count_if(prepared.member_states.begin(), prepared.member_states.end(), is_terminal_group_state)
    );
    return prepared;
}

PreparedGroupVectors
prepare_group_vectors(TaskSlotState &state, int32_t group_size, GroupMemberState initial_member_state) {
    std::lock_guard<std::mutex> lk(state.group_mu);
    return prepare_group_vectors_locked(state, group_size, initial_member_state);
}

void commit_group_vectors_locked(TaskSlotState &state, PreparedGroupVectors &prepared) noexcept {
    if (!prepared.replaces_existing()) return;
    state.group_member_states.swap(prepared.member_states);
    state.group_member_outcomes.swap(prepared.member_outcomes);
    state.group_terminal_count.store(prepared.terminal_count, std::memory_order_relaxed);
}

void reset_group_state_locked(TaskSlotState &state, GroupMemberState initial_member_state) noexcept {
    // Exact-sized storage is prepared while BUILDING and defensively repaired
    // before the dispatch claim. Everything after READY -> RUNNING is now a
    // no-allocation commit.
    std::fill(state.group_member_states.begin(), state.group_member_states.end(), initial_member_state);
    std::fill(state.group_member_outcomes.begin(), state.group_member_outcomes.end(), EndpointOutcome::SKIPPED);
    state.group_terminal_count.store(0, std::memory_order_relaxed);
    state.pending_host_prepares = 0;
    state.retained_stage_bytes = 0;
    state.group_failed = false;
    state.group_first_failure_index = -1;
    state.group_first_failure_message.clear();
}

}  // namespace

// =============================================================================
// Scheduler
// =============================================================================

void Scheduler::start(const Config &cfg) {
    if (cfg.ring == nullptr || cfg.ready_sub_queue == nullptr || cfg.ready_next_level_queues == nullptr ||
        cfg.manager == nullptr || !cfg.enqueue_ready_cb)
        throw std::invalid_argument("Scheduler::start: null config fields");
    if (cfg.reservation_stall_warn_after < std::chrono::milliseconds::zero()) {
        throw std::invalid_argument("Scheduler::start: negative reservation stall warning interval");
    }
    cfg_ = cfg;
    opretry_frozen_.store(false);
    opretry_give_up_.store(false);
    opretry_task_ = INVALID_SLOT;
    opretry_faulted_ = false;
    opretry_phase_ = OpRetryPhase::Idle;
    opretry_attempt_ = opretry_accepted_count_ = 0;
    opretry_completion_.reset();
    opretry_withdrawn_.clear();

    {
        // run()'s observed generation restarts at zero, so any advance here
        // arms the first round.
        std::lock_guard<std::mutex> lk(completion_mu_);
        ++wake_generation_;
    }
    dispatch_round_count_.store(0, std::memory_order_relaxed);
    reservation_stall_episode_.reset();
    dispatch_mode_.store(DispatchMode::RUNNING, std::memory_order_relaxed);
    running_.store(true, std::memory_order_release);
    sched_thread_ = std::thread(&Scheduler::run, this);
}

void Scheduler::stop_dispatch_for_close() {
    // Finish any queue-to-endpoint handoff. Keep progressing existing work
    // and control replies until the owner has recovered child Host mappings.
    std::lock_guard<std::mutex> lk(loop_mu_);
    stop_dispatch_from_progress();
}

void Scheduler::stop_dispatch_from_progress() {
    auto expected = DispatchMode::RUNNING;
    if (dispatch_mode_.compare_exchange_strong(expected, DispatchMode::CONTROL_ONLY, std::memory_order_release) &&
        opretry_frozen())
        give_up_opretry();
}

void Scheduler::request_stop() {
    if (cfg_.opretry_enabled) {
        // Serialize closing with the final retry settlement.
        std::lock_guard<std::mutex> lock(loop_mu_);
        dispatch_mode_.store(DispatchMode::STOPPING, std::memory_order_release);
        if (opretry_frozen()) give_up_opretry();
    } else dispatch_mode_.store(DispatchMode::STOPPING, std::memory_order_release);
    if (running_.load(std::memory_order_acquire)) cfg_.manager->stop_workers();
    {
        std::lock_guard<std::mutex> lk(completion_mu_);
        ++wake_generation_;
    }
    completion_cv_.notify_all();
}

void Scheduler::stop() {
    request_stop();

    if (sched_thread_.joinable()) sched_thread_.join();
    if (opretry_thread_.joinable()) opretry_thread_.join();

    running_.store(false, std::memory_order_release);
}

// =============================================================================
// Endpoint completion callback
// =============================================================================

bool Scheduler::opretry_accepted(const WorkerDispatch &dispatch) {
    if (!opretry_holds(dispatch.task_slot) || opretry_attempt_ == 0) return false;
    // A late accept still belongs to this logical task, but cannot satisfy its coordination deadline.
    if (std::chrono::steady_clock::now() < opretry_deadline_) ++opretry_accepted_count_;
    opretry_cv_.notify_all();
    return true;  // A replay is not a second logical submission of this TaskSlot.
}

std::chrono::steady_clock::time_point Scheduler::opretry_deadline() const {
    return cfg_.opretry_timeout_s == 0 ?
               std::chrono::steady_clock::time_point::max() :
               std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                      std::chrono::duration<double>(cfg_.opretry_timeout_s)
                                                  );
}

void Scheduler::worker_fault(const WorkerCompletion &completion) {
    if (!cfg_.opretry_enabled || dispatch_mode_.load() != DispatchMode::RUNNING) return;
    if (opretry_frozen()) {
        if (opretry_holds(completion.task_slot) && opretry_phase_ == OpRetryPhase::AttemptActive && !opretry_faulted_) {
            opretry_faulted_ = true;
            opretry_deadline_ = opretry_deadline();
            opretry_cv_.notify_all();
        }
        return;
    }
    auto &slot = *cfg_.ring->slot_state(completion.task_slot);
    if (slot.worker_type != WorkerType::NEXT_LEVEL) return;
    opretry_task_ = completion.task_slot;
    opretry_error_ = completion.error_message;
    opretry_phase_ = OpRetryPhase::Coordinating;
    opretry_attempt_ = 0;
    opretry_deadline_ = opretry_deadline();
    opretry_frozen_.store(true, std::memory_order_release);
    HostLogger::get_instance().log(
        simpler::log::LogLevel::WARN, __func__, "[OPRETRY] FAULT task_slot=%lld worker=%d: %s",
        static_cast<long long>(completion.task_slot), completion.worker_id, completion.error_message.c_str()
    );
    opretry_thread_ = std::thread(&Scheduler::coordinate_opretry, this);
}

void Scheduler::control_opretry_group(
    uint64_t command, const char *operation, std::chrono::steady_clock::time_point deadline
) {
    std::vector<int32_t> workers;
    std::vector<uint64_t> dispatches;
    uint64_t run_id;
    {
        std::lock_guard<std::mutex> lock(loop_mu_);
        if (dispatch_mode_.load() != DispatchMode::RUNNING || opretry_give_up_.load())
            throw std::runtime_error("opretry interrupted by worker closing");
        const auto &slot = *cfg_.ring->slot_state(opretry_task_);
        workers = slot.target_worker_ids;
        dispatches = slot.opretry_dispatch_ids;
        run_id = slot.run_id;
    }
    std::vector<std::string> errors(workers.size());
    std::vector<std::thread> controls;
    try {
        for (size_t i = 0; i < workers.size(); ++i) {
            controls.emplace_back([&, i] {
                try {
                    const bool bounded = deadline != std::chrono::steady_clock::time_point::max();
                    const auto left =
                        bounded ? std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count() :
                                  -1.0;
                    if (bounded && left <= 0) throw std::runtime_error("opretry control deadline expired");
                    if (i >= dispatches.size() || dispatches[i] == 0)
                        throw std::runtime_error("opretry member has no dispatch identity");
                    const uint64_t packet[] = {
                        run_id, dispatches[i], static_cast<uint64_t>(opretry_task_),
                        bounded ? std::max<uint64_t>(1, static_cast<uint64_t>(left * 1000)) : 0
                    };
                    cfg_.manager->control_payload(
                        WorkerType::NEXT_LEVEL, workers[i], command, packet, sizeof(packet), left
                    );
                } catch (const std::exception &error) {
                    errors[i] = error.what();
                }
            });
        }
    } catch (const std::exception &error) {
        HostLogger::get_instance().log(
            simpler::log::LogLevel::ERROR, __func__, "[OPRETRY] %s control launch failed: %s", operation, error.what()
        );
    }
    for (auto &control : controls)
        control.join();
    const bool succeeded = controls.size() == workers.size() && !workers.empty() &&
                           std::all_of(
                               errors.begin(), errors.end(),
                               [](const auto &error) {
                                   return error.empty();
                               }
                           ) &&
                           std::chrono::steady_clock::now() < deadline;
    HostLogger::get_instance().log(
        simpler::log::LogLevel::WARN, __func__, "[OPRETRY] GROUP_%s_%s task_slot=%lld", operation,
        succeeded ? "SUCCEEDED" : "FAILED", static_cast<long long>(opretry_task_)
    );
    if (!succeeded) {
        for (size_t i = 0; i < errors.size(); ++i)
            if (!errors[i].empty())
                HostLogger::get_instance().log(
                    simpler::log::LogLevel::ERROR, __func__, "[OPRETRY] %s_FAILED worker=%d: %s", operation, workers[i],
                    errors[i].c_str()
                );
        throw std::runtime_error(std::string("opretry group ") + operation + " failed");
    }
}

void Scheduler::give_up_opretry() {
    if (!opretry_give_up_.exchange(true, std::memory_order_acq_rel) && cfg_.on_task_failed_cb)
        cfg_.on_task_failed_cb(opretry_task_, opretry_error_);
    opretry_cv_.notify_all();
}

void Scheduler::coordinate_opretry() {
    try {
        std::unique_lock<std::mutex> lock(loop_mu_);
        const auto interrupted = [&] {
            return dispatch_mode_.load() != DispatchMode::RUNNING || opretry_give_up_.load();
        };
        const auto wait = [&](auto ready, std::chrono::steady_clock::time_point deadline) {
            const auto done = [&] {
                return interrupted() || ready();
            };
            if (deadline == std::chrono::steady_clock::time_point::max()) opretry_cv_.wait(lock, done);
            else if (!opretry_cv_.wait_until(lock, deadline, done))
                throw std::runtime_error("opretry coordination timeout expired");
            if (interrupted()) throw std::runtime_error("opretry interrupted");
        };
        // A peer may already have failed this run through normal completion.
        const auto run = cfg_.ring->slot_state(opretry_task_)->run_id;
        if (cfg_.run_failed_cb && cfg_.run_failed_cb(run))
            throw std::runtime_error("run failed before opretry coordination");
        for (;;) {
            const auto deadline = opretry_deadline_;
            opretry_phase_ = OpRetryPhase::Coordinating;
            lock.unlock();
            control_opretry_group(CTRL_OPRETRY_STOP, "STOP", deadline);
            lock.lock();
            if (interrupted() || opretry_attempt_ >= cfg_.opretry_retry_count)
                throw std::runtime_error("opretry retry count exhausted or execution closing");
            lock.unlock();
            // STOP includes each owner's SDMA stop. Workspace preparation starts only after all ACKs.
            control_opretry_group(CTRL_OPRETRY_PREPARE, "PREPARE", deadline);
            lock.lock();
            // PREPARE retires native ownership; progress must collect every old endpoint result.
            wait(
                [&] {
                    return opretry_completion_.has_value();
                },
                deadline
            );
            opretry_faulted_ = false;
            opretry_accepted_count_ = 0;
            ++opretry_attempt_;
            opretry_phase_ = OpRetryPhase::DispatchPending;
            notify_ready();
            wait(
                [&] {
                    return opretry_faulted_ ||
                           (opretry_phase_ == OpRetryPhase::AttemptActive &&
                            opretry_accepted_count_ == cfg_.ring->slot_state(opretry_task_)->target_worker_ids.size());
                },
                deadline
            );
            if (opretry_faulted_) continue;
            // Execution uses the native completion observer's existing per-wait timeouts.
            wait(
                [&] {
                    return opretry_faulted_ || opretry_completion_.has_value();
                },
                std::chrono::steady_clock::time_point::max()
            );
            if (opretry_faulted_) continue;
            if (is_failure(opretry_completion_->outcome)) throw std::runtime_error(opretry_completion_->error_message);
            lock.unlock();
            control_opretry_group(CTRL_OPRETRY_COMMIT, "COMMIT", opretry_deadline());
            break;
        }
    } catch (const std::exception &error) {
        HostLogger::get_instance().log(
            simpler::log::LogLevel::ERROR, __func__, "[OPRETRY] GIVE_UP task_slot=%lld: %s",
            static_cast<long long>(opretry_task_), error.what()
        );
        {
            std::lock_guard<std::mutex> lock(loop_mu_);
            give_up_opretry();
            // CONTROL_ONLY retains the child endpoints for terminal resource recovery.
            if (dispatch_mode_.load() != DispatchMode::CONTROL_ONLY) cfg_.manager->stop_workers();
        }
    }
    {
        std::lock_guard<std::mutex> lock(loop_mu_);
        opretry_phase_ = OpRetryPhase::Finished;
    }
    notify_ready();
}

void Scheduler::advance_opretry() {
    if (opretry_phase_ == OpRetryPhase::Finished) {
        opretry_thread_.join();
        opretry_phase_ = OpRetryPhase::Idle;
        if (dispatch_mode_.load() != DispatchMode::RUNNING) give_up_opretry();
        if (!opretry_give_up_.load()) {
            if (cfg_.on_opretry_committed_cb) cfg_.on_opretry_committed_cb(opretry_task_);
            HostLogger::get_instance().log(
                simpler::log::LogLevel::WARN, __func__, "[OPRETRY] RETRY_COMMIT task_slot=%lld attempt=%u",
                static_cast<long long>(opretry_task_), opretry_attempt_
            );
            opretry_frozen_.store(false, std::memory_order_release);
        }
        if (opretry_completion_) {
            auto completion = std::move(*opretry_completion_);
            opretry_completion_.reset();
            on_task_complete(completion);
        }
    }
    if (opretry_phase_ == OpRetryPhase::DispatchPending && dispatch_mode_.load() == DispatchMode::RUNNING &&
        !opretry_give_up_.load())
        dispatch_opretry();
    if (opretry_give_up_.load()) {
        auto withdrawn = std::move(opretry_withdrawn_);
        opretry_withdrawn_.clear();
        for (auto &entry : withdrawn) {
            entry.opretry_withdrawn = false;
            entry.outcome = EndpointOutcome::TASK_FAILURE;
            entry.error_message = "opretry gave up after withdrawing unsubmitted task";
            worker_done(std::move(entry));
        }
        fail_ready_tasks_on_opretry_give_up();
    }
}

void Scheduler::dispatch_opretry() {
    if (std::chrono::steady_clock::now() >= opretry_deadline_) return;
    auto &slot = *cfg_.ring->slot_state(opretry_task_);
    if (slot.state.load() != TaskState::RUNNING || (cfg_.active_run_cb && cfg_.active_run_cb() != slot.run_id)) {
        give_up_opretry();
        return;
    }
    std::vector<WorkerThread *> workers;
    for (int32_t id : slot.target_worker_ids) {
        auto *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, id);
        // PREPARE has retired the owners; progress still collects their terminal/withdrawal entries.
        if (worker->busy()) return;
        if (!worker->can_dispatch()) return;
        workers.push_back(worker);
    }
    // A group is returned to READY only after every member returned its unsubmitted entry.
    for (const auto &withdrawn : opretry_withdrawn_) {
        const auto &successor = *cfg_.ring->slot_state(withdrawn.task_slot);
        for (const auto member : successor.target_worker_ids) {
            if (std::find(slot.target_worker_ids.begin(), slot.target_worker_ids.end(), member) ==
                slot.target_worker_ids.end()) {
                // This episode cannot stop or withdraw a member outside A's participant set.
                give_up_opretry();
                return;
            }
        }
        const auto count = std::count_if(opretry_withdrawn_.begin(), opretry_withdrawn_.end(), [&](const auto &entry) {
            return entry.task_slot == withdrawn.task_slot;
        });
        if (count != cfg_.ring->slot_state(withdrawn.task_slot)->group_size()) return;
    }
    std::sort(opretry_withdrawn_.begin(), opretry_withdrawn_.end(), [](const auto &a, const auto &b) {
        return a.task_slot < b.task_slot;
    });
    while (!opretry_withdrawn_.empty()) {
        const auto task = opretry_withdrawn_.front().task_slot;
        auto &successor = *cfg_.ring->slot_state(task);
        successor.state.store(TaskState::READY, std::memory_order_release);
        cfg_.enqueue_ready_cb(task);
        opretry_withdrawn_.erase(
            std::remove_if(
                opretry_withdrawn_.begin(), opretry_withdrawn_.end(),
                [&](const auto &entry) {
                    return entry.task_slot == task;
                }
            ),
            opretry_withdrawn_.end()
        );
    }
    if (slot.is_group()) {
        std::lock_guard<std::mutex> lock(slot.group_mu);
        reset_group_state_locked(slot, GroupMemberState::RUNNING);
    }
    // Keep the old failure until every worker can accept the replacement.
    opretry_completion_.reset();
    opretry_phase_ = OpRetryPhase::AttemptActive;
    HostLogger::get_instance().log(
        simpler::log::LogLevel::WARN, __func__, "[OPRETRY] RETRY_DISPATCH task_slot=%lld attempt=%u",
        static_cast<long long>(opretry_task_), opretry_attempt_
    );
    for (size_t i = 0; i < workers.size(); ++i)
        dispatch_claimed(workers[i], WorkerDispatch{opretry_task_, static_cast<int32_t>(i)}, false);
    opretry_cv_.notify_all();
}

void Scheduler::worker_done(WorkerCompletion completion) {
    TaskSlotState &s = *cfg_.ring->slot_state(completion.task_slot);
    if (completion.opretry_withdrawn) {
        opretry_withdrawn_.push_back(std::move(completion));
        opretry_cv_.notify_all();
        return;
    }
    // Only FAULTED requests a retry. An independent terminal failure also vetoes an active retry of this run.
    if (is_failure(completion.outcome) && opretry_frozen() && !opretry_give_up_.load() &&
        !completion.opretry_retired && s.run_id == cfg_.ring->slot_state(opretry_task_)->run_id)
        give_up_opretry();
    bool failure_reported =
        is_failure(completion.outcome) && !(opretry_holds(completion.task_slot) && !opretry_give_up_.load());
    if (failure_reported && cfg_.on_task_failed_cb) {
        cfg_.on_task_failed_cb(completion.task_slot, completion.error_message);
    }
    if (failure_reported) cfg_.manager->request_peer_cancel(s.run_id);

    // Group aggregation: only push to completion queue when ALL workers done
    if (s.is_group()) {
        WorkerCompletion terminal = completion;
        {
            std::unique_lock<std::mutex> lk(s.group_mu);
            const int32_t group_size = s.group_size();
            PreparedGroupVectors prepared =
                prepare_group_vectors_locked(s, group_size, GroupMemberState::NOT_DISPATCHED);
            commit_group_vectors_locked(s, prepared);
            bool invalid_group_index = completion.group_index < 0 || completion.group_index >= group_size;
            if (invalid_group_index) {
                terminal.outcome = EndpointOutcome::ENDPOINT_FAILURE;
                terminal.error_message = "Scheduler::worker_done: group_index " +
                                         std::to_string(completion.group_index) + " out of range for group_size " +
                                         std::to_string(group_size);
            }

            int32_t index = invalid_group_index ? -1 : terminal.group_index;
            if (index >= 0 && index < group_size) {
                GroupMemberState &member_state = s.group_member_states[static_cast<size_t>(index)];
                if (is_terminal_group_state(member_state)) {
                    lk.unlock();
                    notify_ready();
                    return;
                }

                if (terminal.outcome == EndpointOutcome::SUCCESS) {
                    member_state = GroupMemberState::SUCCESS;
                } else {
                    member_state = GroupMemberState::FAILED;
                    if (!s.group_failed) {
                        s.group_first_failure_index = index;
                        s.group_first_failure_message = terminal.error_message;
                    }
                    s.group_failed = true;
                }
                s.retained_stage_bytes += terminal.retained_stage_bytes;
                s.group_member_outcomes[static_cast<size_t>(index)] = terminal.outcome;
                s.group_terminal_count.fetch_add(1, std::memory_order_acq_rel);
            } else {
                if (!s.group_failed) {
                    s.group_first_failure_index = -1;
                    s.group_first_failure_message = terminal.error_message;
                }
                s.group_failed = true;
            }

            if (s.group_failed) {
                for (int32_t i = 0; i < group_size; ++i) {
                    GroupMemberState &member_state = s.group_member_states[static_cast<size_t>(i)];
                    if (is_terminal_group_state(member_state)) continue;
                    if (!invalid_group_index && member_state != GroupMemberState::NOT_DISPATCHED) continue;
                    member_state = GroupMemberState::SKIPPED;
                    s.group_member_outcomes[static_cast<size_t>(i)] = EndpointOutcome::SKIPPED;
                    s.group_terminal_count.fetch_add(1, std::memory_order_acq_rel);
                }
            }

            if (s.group_terminal_count.load(std::memory_order_acquire) < group_size) {
                lk.unlock();
                notify_ready();
                return;
            }

            terminal.retained_stage_bytes = s.retained_stage_bytes;
            if (s.group_failed) {
                int32_t failure_index = s.group_first_failure_index;
                terminal.group_index = failure_index;
                terminal.outcome = EndpointOutcome::TASK_FAILURE;
                if (failure_index >= 0 && failure_index < group_size) {
                    EndpointOutcome member_outcome = s.group_member_outcomes[static_cast<size_t>(failure_index)];
                    if (is_failure(member_outcome)) terminal.outcome = member_outcome;
                }
                terminal.error_message = s.group_first_failure_message;
            } else {
                terminal.outcome = EndpointOutcome::SUCCESS;
                terminal.error_message.clear();
            }
        }
        completion = std::move(terminal);
    }

    const auto bytes = s.remote_sidecar_for(0).stage_bytes;
    if (bytes) {
        const size_t retained = completion.retained_stage_bytes;
        if (retained) retained_stage_bytes_.fetch_add(retained);
        staged_bytes_.fetch_sub(bytes - retained);
    }
    if (!failure_reported && is_failure(completion.outcome) &&
        !(opretry_holds(completion.task_slot) && !opretry_give_up_.load())) {
        if (cfg_.on_task_failed_cb) cfg_.on_task_failed_cb(completion.task_slot, completion.error_message);
        cfg_.manager->request_peer_cancel(s.run_id);
    }

    {
        std::lock_guard<std::mutex> lk(completion_mu_);
        completion_queue_.push(std::move(completion));
    }
    completion_cv_.notify_one();
}

void Scheduler::notify_ready() {
    {
        std::lock_guard<std::mutex> lk(completion_mu_);
        ++wake_generation_;
    }
    completion_cv_.notify_one();
}

// =============================================================================
// Scheduler loop
// =============================================================================

void Scheduler::run() {
    if (cfg_.transport_progress) cfg_.transport_progress->scheduler_started();
    uint64_t observed_wake_generation = 0;
#if SIMPLER_HOST_STRACE
    // Iterations that neither drained nor dispatched, since the last iteration
    // that did. The loop skips its wait whenever any worker is busy, so its
    // iteration count is bounded by CPU speed rather than by work — a span per
    // iteration would be unbounded. Carrying the count on the next span that
    // does describe work keeps the spin ratio observable at zero records.
    uint64_t spins = 0;
#endif
    while (true) {
        bool wake_advanced = false;
        {
            std::unique_lock<std::mutex> lk(completion_mu_);
            auto ready = [this, &observed_wake_generation] {
                return !completion_queue_.empty() || wake_generation_ != observed_wake_generation;
            };
            if (!cfg_.manager->any_busy()) {
                auto stall_deadline = reservation_stall_deadline();
                if (cfg_.transport_progress) {
                    // Local readiness wakes the CV directly. An idle MPI peer has no local wake source.
                    const auto mpi_deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(100);
                    if (!stall_deadline || mpi_deadline < *stall_deadline) stall_deadline = mpi_deadline;
                }
                if (stall_deadline.has_value()) {
                    completion_cv_.wait_until(lk, *stall_deadline, ready);
                } else {
                    completion_cv_.wait(lk, ready);
                }
            }
            wake_advanced = wake_generation_ != observed_wake_generation;
            observed_wake_generation = wake_generation_;
        }

#if SIMPLER_HOST_STRACE
        // Outside the loop_mu_ acquisition below, so a span covers the wait for
        // that lock: the gap between two spans is then the condition-variable
        // wait alone, which is the "no work to do" reading the span cannot give.
        const bool trace_loop = simpler::host_trace::enabled();
        const int64_t loop_start_ns = trace_loop ? simpler::host_trace::now_ns() : 0;
        const uint64_t dispatched_before = dispatched_total_.load(std::memory_order_relaxed);
#endif

        if (cfg_.transport_progress) cfg_.transport_progress->poll();

        // Hold loop_mu_ across the entire slot-touching body so quiescent
        // compaction cannot free TaskSlotStates while on_task_complete or
        // dispatch_ready is still reading them.
        std::unique_lock<std::mutex> loop_lk(loop_mu_);


        cfg_.manager->progress();
        // Phase 1: drain completions
        [[maybe_unused]] uint64_t drained = 0;
        while (true) {
            WorkerCompletion completion;
            {
                std::lock_guard<std::mutex> lk(completion_mu_);
                if (completion_queue_.empty()) break;
                completion = std::move(completion_queue_.front());
                completion_queue_.pop();
            }
            on_task_complete(completion);
            drained++;
        }

#if SIMPLER_HOST_STRACE
        const int64_t drain_end_ns = trace_loop ? simpler::host_trace::now_ns() : 0;
#endif

        if (opretry_frozen()) advance_opretry();

        // Phase 2: dispatch ready tasks. Once teardown publishes stop, the
        // existing endpoint-owned work drains but no new slot enters a worker.
        if (dispatch_mode_.load(std::memory_order_acquire) == DispatchMode::RUNNING) {
            dispatch_ready(wake_advanced || drained != 0);
        } else {
            cfg_.manager->release_all_active_cohorts();
        }

#if SIMPLER_HOST_STRACE
        const uint64_t dispatched = dispatched_total_.load(std::memory_order_relaxed) - dispatched_before;
        if (drained == 0 && dispatched == 0) {
            spins++;
        } else {
            if (trace_loop) {
                const int64_t loop_end_ns = simpler::host_trace::now_ns();
                const std::string loop_attrs =
                    "role=scheduler drained=" + std::to_string(drained) + " dispatched=" + std::to_string(dispatched) +
                    " drain_ns=" + std::to_string(drain_end_ns - loop_start_ns) + " spins=" + std::to_string(spins);
                simpler::host_trace::emit(
                    simpler::host_trace::host_span_name(simpler::host_trace::HostSpan::SchedulerLoop), 0, 0, 0,
                    loop_start_ns, loop_end_ns - loop_start_ns, loop_attrs.c_str()
                );
            }
            spins = 0;
        }
#endif

        // Exit after endpoint ownership and the coordinator have both returned.
        if (dispatch_mode_.load(std::memory_order_acquire) == DispatchMode::STOPPING) {
            if (!cfg_.manager->any_busy() && !opretry_thread_.joinable()) {
                // Final drain
                while (true) {
                    WorkerCompletion completion;
                    {
                        std::lock_guard<std::mutex> lk(completion_mu_);
                        if (completion_queue_.empty()) break;
                        completion = std::move(completion_queue_.front());
                        completion_queue_.pop();
                    }
                    on_task_complete(completion);
                }
                break;  // loop_lk released on scope exit before exiting run()
            }
        }
        loop_lk.unlock();
        if (cfg_.transport_progress) cfg_.transport_progress->post();
    }
    if (cfg_.transport_progress) cfg_.transport_progress->scheduler_stopped();
}

// =============================================================================
// on_task_complete / try_consume
// =============================================================================

void Scheduler::on_task_complete(const WorkerCompletion &completion) {
    const bool retry_target = opretry_holds(completion.task_slot);
    // The coordinator may still reference this TaskSlot during terminal cleanup.
    if (retry_target && opretry_thread_.joinable()) {
        opretry_completion_ = completion;
        opretry_cv_.notify_all();
        return;
    }
    TaskSlot slot = completion.task_slot;
    TaskSlotState &s = *cfg_.ring->slot_state(slot);
    bool failed = is_failure(completion.outcome) || (retry_target && opretry_give_up_.load());

    std::string failure_message;
    if (failed) {
        failure_message = completion.error_message;
        if (retry_target && failure_message.empty()) failure_message = "opretry abandoned";
    }

    // The transition and the consumer snapshot are one decision, taken under
    // fanout_mu. A task wiring itself onto this slot holds the same lock while
    // it appends itself and reads the state, so it either lands in `consumers`
    // — and is released or poisoned below — or sees the terminal state and
    // handles it in submit. Splitting the two lets a consumer register as a
    // live fanin after the snapshot and never be released, or observe
    // COMPLETED, decline to count the fanin, and still be released here, which
    // makes it READY one producer early.
    std::vector<TaskSlot> consumers;
    std::vector<TaskSlot> producers;
    {
        std::lock_guard<std::mutex> lk(s.fanout_mu);
        consumers = s.fanout_consumers;
        producers = s.fanin_producers;
        if (failed) s.failure_message.swap(failure_message);
        s.state.store(failed ? TaskState::FAILED : TaskState::COMPLETED, std::memory_order_release);
        if (s.completion) {
            if (failed) {
                s.completion->fail(s.failure_message);
            } else {
                s.completion->succeed();
            }
        }
    }
    for (TaskSlot consumer : consumers) {
        if (failed) {
            poison_task(consumer, s.failure_message);
            continue;
        }
        TaskSlotState &cs = *cfg_.ring->slot_state(consumer);
        cs.fanin_released.fetch_add(1, std::memory_order_acq_rel);
        // A consumer still BUILDING is not readiable, and this release is not
        // lost: submit's publication compares the pair under the same lock.
        if (try_mark_ready(cs)) {
            cfg_.enqueue_ready_cb(consumer);
        }
    }

    try_consume(slot);

    // Deferred release: release one fanout ref on each producer this task consumed.
    for (TaskSlot prod : producers) {
        try_consume(prod);
    }
}

void Scheduler::poison_task(TaskSlot slot, const std::string &root_message) {
    TaskSlotState &s = *cfg_.ring->slot_state(slot);
    std::optional<TaskState> claimed = claim_task_failure(s, root_message);
    // Not claimable: RUNNING or COMPLETED is owned by the device until its own
    // completion arrives, and FAILED/CONSUMED/FREE is already someone else's.
    // Cancellation is the only contender allowed to take over an existing
    // debt, because it runs after graph submission has closed and therefore
    // knows a BUILDING slot no longer has a submitting owner.
    if (!claimed.has_value()) return;
    // Claimed while submit was still wiring it: submit finishes the
    // propagation, using the counters only it can know are final.
    if (*claimed == TaskState::BUILDING) return;

    mark_group_members_skipped(s, root_message);

    std::vector<TaskSlot> consumers;
    std::vector<TaskSlot> producers;
    {
        std::lock_guard<std::mutex> lk(s.fanout_mu);
        consumers = s.fanout_consumers;
        producers = s.fanin_producers;
    }
    for (TaskSlot consumer : consumers) {
        poison_task(consumer, root_message);
    }

    // All fallible preparation, including recursive poison, finishes before
    // any non-repeatable release. This claimant owns the propagation
    // exclusively; cancellation does not take over scheduler-owned debt.
    try_consume(slot);
    for (TaskSlot prod : producers) {
        try_consume(prod);
    }
}

void Scheduler::try_consume(TaskSlot slot) {
    TaskSlotState &s = *cfg_.ring->slot_state(slot);
    int32_t released = s.fanout_released.fetch_add(1, std::memory_order_acq_rel) + 1;
    int32_t total;
    {
        std::lock_guard<std::mutex> lk(s.fanout_mu);
        total = s.fanout_total;
    }
    if (released >= total + 1) {
        TaskState state = s.state.load(std::memory_order_acquire);
        if (state == TaskState::COMPLETED || state == TaskState::FAILED) {
            if (cfg_.on_consumed_cb) cfg_.on_consumed_cb(slot);
        }
    }
}

void Scheduler::fail_ready_tasks_on_opretry_give_up() {
    // GIVE_UP stops all endpoints; queued roots still owe normal failure propagation.
    const auto fail = [this](TaskSlot slot) {
        auto &task = *cfg_.ring->slot_state(slot);
        if (task.state.load(std::memory_order_acquire) != TaskState::READY) return;
        const std::string message = "opretry gave up before task dispatch";
        if (cfg_.on_task_failed_cb) cfg_.on_task_failed_cb(slot, message);
        poison_task(slot, message);
    };
    TaskSlot slot;
    while (cfg_.ready_next_level_queues->try_pop_group(slot))
        fail(slot);
    for (int32_t worker_id : cfg_.ready_next_level_queues->worker_ids()) {
        while (cfg_.ready_next_level_queues->try_pop_single(worker_id, slot))
            fail(slot);
    }
    while (cfg_.ready_sub_queue->try_pop(slot))
        fail(slot);
}

// =============================================================================
// Dispatch — delegates to WorkerManager
// =============================================================================

// The NEXT_LEVEL worker-id set is fixed by Worker::init() (NextLevelReadyQueues
// is reset once, before scheduling starts) and every queued/targeted worker id
// is validated in Orchestrator::submit_impl. The endpoint lane resolves expected
// lane/capacity/stopping rejections through exactly one complete_unpublished
// call, under the same non-throwing completion-callback contract as ordinary
// endpoint completion.
void Scheduler::dispatch_ready(bool scan_preparable) {
    if (opretry_frozen()) return;
    dispatch_round_count_.fetch_add(1, std::memory_order_relaxed);
    std::optional<RunId> run_snapshot;
    if (cfg_.active_run_cb) {
        RunId active_run = cfg_.active_run_cb();
        if (active_run == INVALID_RUN_ID) {
            if (scan_preparable) dispatch_preparable_next_level_singles();
            return;
        }
        run_snapshot = active_run;
        cfg_.manager->activate_prepared_run(active_run);
    }

    // Group reservations and every queue pop in one pass belong to the same
    // whole-run FIFO head, even if a completion advances the head mid-pass.
    NextLevelGroupDispatchResult last_group_result;
    bool group_arrived_between_phases = false;
    do {
        last_group_result = dispatch_next_level_group(run_snapshot);
        update_reservation_stall(last_group_result);
        if (cfg_.after_group_phase_cb) cfg_.after_group_phase_cb();
        group_arrived_between_phases = dispatch_next_level_singles(
            last_group_result.reserved_worker_ids, run_snapshot, last_group_result.blocked_group_slot == INVALID_SLOT
        );
    } while (group_arrived_between_phases);
    dispatch_sub_ready(run_snapshot);
    dispatch_targeted_sub_ready(run_snapshot);
    if (run_snapshot) release_active_cohort_if_ready(*run_snapshot, last_group_result);

    // Publish the active run before staging successors: native endpoint FIFOs
    // order dispatch ids, and an inactive successor cannot lead its predecessor.
    // A busy endpoint keeps this loop spinning, so a full prepared-worker scan
    // is tied to existing scheduler state-change signals rather than every
    // iteration. Completions are included because they can make dependent
    // tasks READY while this thread drains the completion queue.
    if (scan_preparable) dispatch_preparable_next_level_singles();
    if (opretry_frozen()) return;

    // After staging, so a run staged in this very round can be authorized in
    // it rather than waiting for the next wake. Authorization does not move the
    // staged run out of its lane: the predecessor is still executing.
    if (cfg_.early_launch_runs_cb) {
        // Each authorization is independent and idempotent at the lane, so the
        // whole list is offered rather than only its head: a third run becomes
        // authorizable once the second's dispatches are accepted, and nothing
        // later re-announces that on its own.
        for (RunId early_launch : cfg_.early_launch_runs_cb()) {
            if (early_launch != INVALID_RUN_ID) (void)cfg_.manager->authorize_staged_launch(early_launch);
        }
    }
}

bool claim_for_dispatch(TaskSlotState &s) {
    TaskState expected = TaskState::READY;
    return s.state.compare_exchange_strong(
        expected, TaskState::RUNNING, std::memory_order_acq_rel, std::memory_order_acquire
    );
}

bool Scheduler::stage_budget_exhausted(size_t bytes) const {
    return bytes && retained_stage_bytes_.load() > RemoteTaskArgsSidecar::STAGE_BUDGET - bytes;
}

bool Scheduler::stage_budget_busy(size_t bytes) const {
    // Wait for live stages only. A request that cannot fit even after they
    // finish must be failed through the normal claimed-task completion path.
    return bytes && staged_bytes_.load() > RemoteTaskArgsSidecar::STAGE_BUDGET - bytes &&
           !stage_budget_exhausted(bytes);
}

void Scheduler::dispatch_claimed(WorkerThread *worker, WorkerDispatch dispatch, bool prepared, bool active_prepare) {
    if (dispatch.task_slot != INVALID_SLOT && retained_stage_bytes_.load() &&
        stage_budget_exhausted(cfg_.ring->slot_state(dispatch.task_slot)->remote_sidecar_for(0).stage_bytes)) {
        worker_done(
            WorkerCompletion{
                dispatch.task_slot, dispatch.group_index, EndpointOutcome::TASK_FAILURE,
                "Host staging budget held until Worker teardown"
            }
        );
        return;
    }
    dispatched_total_.fetch_add(1, std::memory_order_relaxed);
    // The endpoint lane owns publication failure through one terminal callback.
    // Retrying here after that callback starts can duplicate a partially
    // published completion. The callback contract is the same non-throwing
    // contract used by ordinary endpoint completions.
    if (cfg_.opretry_enabled) {
        auto &ids = cfg_.ring->slot_state(dispatch.task_slot)->opretry_dispatch_ids;
        // A refusal before ID allocation must not leave the preceding attempt's identity.
        if (!ids.empty()) ids.at(dispatch.group_index) = 0;
    }
    if (prepared) worker->dispatch_prepared(dispatch);
    else if (active_prepare) worker->dispatch_active_prepared(dispatch);
    else worker->dispatch(dispatch);
}

bool Scheduler::use_active_cohort_prepare(const std::optional<RunId> &run_snapshot, const WorkerThread *worker) const {
    if (!run_snapshot || *run_snapshot == INVALID_RUN_ID || worker == nullptr) return false;
    if (!worker->caps().supports_cohort_prepare || cfg_.manager->cohort_prepare_worker_count() < 2) return false;
    return !cfg_.manager->any_sub_busy() && cfg_.ready_sub_queue->empty(*run_snapshot);
}

void Scheduler::release_active_cohort_if_ready(RunId active_run, const NextLevelGroupDispatchResult &group_result) {
    if (active_run == INVALID_RUN_ID || cfg_.manager->cohort_prepare_worker_count() < 2) return;

    bool any_awaiting = false;
    bool all_awaiting_staged = true;
    bool force_release = cfg_.manager->any_sub_busy() || !cfg_.ready_sub_queue->empty(active_run);
    bool any_idle_has_queued_ready = false;

    for (int32_t worker_id : cfg_.ready_next_level_queues->worker_ids()) {
        WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (worker == nullptr) continue;
        if (!worker->caps().supports_cohort_prepare) {
            if (worker->busy()) force_release = true;
            continue;
        }
        const WorkerThread::ActiveCohortStatus status = worker->active_cohort_status();
        if (status.awaiting_activation && status.run_id == active_run) {
            any_awaiting = true;
            if (!status.staged) {
                all_awaiting_staged = false;
            } else if (status.disposition == MailboxPreparationDisposition::VALIDATED_ONLY) {
                force_release = true;
            }
        }
        if (!status.occupied) {
            const bool reserved =
                group_result.reserved_worker_ids.find(worker_id) != group_result.reserved_worker_ids.end();
            if (!reserved && !cfg_.ready_next_level_queues->single_empty(worker_id, active_run)) {
                any_idle_has_queued_ready = true;
            }
        }
    }
    if (!any_awaiting) return;
    if (force_release ||
        (all_awaiting_staged && (group_result.blocked_group_slot != INVALID_SLOT || !any_idle_has_queued_ready))) {
        (void)cfg_.manager->activate_active_cohort(active_run);
    }
}

void Scheduler::dispatch_preparable_next_level_singles() {
    if (!cfg_.preparable_runs_cb) return;
    // Staging each nearer successor makes room to stage the one behind it.
    for (RunId run_id : cfg_.preparable_runs_cb()) {
        stage_preparable_run(run_id);
    }
    if (cfg_.preparation_ordered_run_cb) {
        const RunId ordered = cfg_.preparation_ordered_run_cb();
        if (ordered != INVALID_RUN_ID) cfg_.manager->authorize_preparation(ordered);
    }
    if (cfg_.held_enqueue_runs_cb) {
        for (RunId id : cfg_.held_enqueue_runs_cb())
            cfg_.manager->authorize_held_enqueue(id);
    }
}

void Scheduler::stage_preparable_run(RunId run_id) {
    if (run_id == INVALID_RUN_ID || !cfg_.ready_next_level_queues->groups_empty(run_id)) {
        return;
    }

    for (int32_t worker_id : cfg_.ready_next_level_queues->worker_ids()) {
        if (opretry_frozen()) return;
        WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (worker == nullptr || !worker->can_stage()) continue;
        if (cfg_.ready_next_level_queues->single_empty(worker_id, run_id)) continue;
        // Tasks on this worker share their parent run's pipeline lease.
        // Leave its next task ready until the staged dispatch gives back the slot.
        if (worker->has_staged_run(run_id)) continue;
        if (cfg_.can_stage_run_on_worker_cb && !cfg_.can_stage_run_on_worker_cb(run_id, worker_id)) continue;
        TaskSlot slot;
        auto *queues = cfg_.ready_next_level_queues;
        if (!queues->try_front_single(worker_id, run_id, slot)) continue;
        if (!queues->groups_empty(run_id)) return;
        TaskSlotState &state = *cfg_.ring->slot_state(slot);
        if (state.state.load(std::memory_order_acquire) != TaskState::READY) {
            queues->pop_single_if_front(worker_id, run_id, slot);
            continue;
        }
        // A chunked head needs the active lane. Leave it in place so a later inline
        // task cannot take its preparation slot while this Run waits for promotion.
        if (state.run_id != run_id || state.worker_type != WorkerType::NEXT_LEVEL || state.is_group() ||
            state.target_worker_id(0) != worker_id || state.remote_sidecar_for(0).stage_bytes)
            continue;
        if (!queues->pop_single_if_front(worker_id, run_id, slot)) continue;
        if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
        if (!claim_for_dispatch(state)) continue;
        dispatch_claimed(worker, WorkerDispatch{slot, 0}, /*prepared=*/true);
    }
}

void Scheduler::dispatch_sub_ready(const std::optional<RunId> &run_snapshot) {
    if (opretry_frozen()) return;
    TaskSlot slot;
    while (run_snapshot ? cfg_.ready_sub_queue->try_pop(*run_snapshot, slot) : cfg_.ready_sub_queue->try_pop(slot)) {
        TaskSlotState &s = *cfg_.ring->slot_state(slot);
        if (s.state.load(std::memory_order_acquire) != TaskState::READY) continue;
        if (run_snapshot && s.run_id != *run_snapshot) {
            cfg_.enqueue_ready_cb(slot);
            return;
        }
        if (s.worker_type != WorkerType::SUB) {
            throw std::runtime_error("Scheduler::dispatch_sub_ready: misrouted task slot");
        }

        const int32_t group_size = s.group_size();
        std::vector<WorkerThread *> workers;
        workers.reserve(static_cast<size_t>(group_size));
        for (int32_t i = 0; i < group_size; ++i) {
            WorkerThread *worker = cfg_.manager->pick_idle_sub_excluding(workers);
            if (worker == nullptr) {
                // Through the same entry point as every other requeue: pushing
                // straight onto the queue skips the check that this run is
                // still live, and would rebuild a partition retire has erased.
                cfg_.enqueue_ready_cb(slot);
                return;
            }
            workers.push_back(worker);
        }

        if (s.is_group()) {
            // The expected path is allocation-free because submit prepared
            // exact-sized storage while BUILDING. Repair any violated invariant
            // into local storage while the slot is still cancellation-claimable.
            // Do not publish that storage unless this scheduler wins the claim:
            // cancellation may have marked the shared vectors terminal meanwhile.
            PreparedGroupVectors prepared = prepare_group_vectors(s, group_size, GroupMemberState::NOT_DISPATCHED);
            if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
            {
                // Acquire the only fallible synchronization primitive before
                // publishing RUNNING; the commit after the claim only fills
                // existing storage and resets scalar metadata.
                std::lock_guard<std::mutex> lk(s.group_mu);
                if (!claim_for_dispatch(s)) continue;
                commit_group_vectors_locked(s, prepared);
                reset_group_state_locked(s, GroupMemberState::NOT_DISPATCHED);
            }
        } else {
            if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
            if (!claim_for_dispatch(s)) continue;
        }
        for (int32_t i = 0; i < group_size; ++i) {
            if (s.is_group()) {
                std::lock_guard<std::mutex> lk(s.group_mu);
                GroupMemberState &member_state = s.group_member_states[static_cast<size_t>(i)];
                if (member_state != GroupMemberState::NOT_DISPATCHED || s.group_failed) continue;
                member_state = GroupMemberState::RUNNING;
            }
            dispatch_claimed(workers[static_cast<size_t>(i)], WorkerDispatch{slot, i}, /*prepared=*/false);
        }
    }
}

void Scheduler::dispatch_targeted_sub_ready(const std::optional<RunId> &run_snapshot) {
    auto *queues = cfg_.targeted_sub_queues;
    if (queues == nullptr) return;

    for (int32_t worker_id : queues->pending_worker_ids()) {
        WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::SUB, worker_id);
        TaskSlot slot;
        while (worker->idle() && queues->try_pop_single(worker_id, run_snapshot, slot)) {
            TaskSlotState &s = *cfg_.ring->slot_state(slot);
            if (s.state.load(std::memory_order_acquire) != TaskState::READY) continue;
            if (run_snapshot && s.run_id != *run_snapshot) {
                cfg_.enqueue_ready_cb(slot);
                break;
            }
            if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
            if (!claim_for_dispatch(s)) continue;
            dispatch_claimed(worker, WorkerDispatch{slot, 0}, /*prepared=*/false);
        }
    }
}

Scheduler::NextLevelGroupDispatchResult Scheduler::dispatch_next_level_group(const std::optional<RunId> &run_snapshot) {
    TaskSlot slot;
    while (run_snapshot ? cfg_.ready_next_level_queues->try_front_group(*run_snapshot, slot) :
                          cfg_.ready_next_level_queues->try_front_group(slot)) {
        if (opretry_frozen()) return {};
        TaskSlotState &s = *cfg_.ring->slot_state(slot);
        if (s.state.load(std::memory_order_acquire) != TaskState::READY) {
            cfg_.ready_next_level_queues->pop_group_if_front(run_snapshot, slot);
            continue;
        }
        if (run_snapshot && s.run_id != *run_snapshot) return {};
        if (s.worker_type != WorkerType::NEXT_LEVEL || !s.is_group()) {
            throw std::runtime_error("Scheduler::dispatch_next_level_group: misrouted task slot");
        }

        const int32_t group_size = s.group_size();
        NextLevelGroupDispatchResult result;
        result.blocked_group_slot = slot;
        std::vector<WorkerThread *> workers;
        workers.reserve(static_cast<size_t>(group_size));
        result.reserved_worker_ids.reserve(static_cast<size_t>(group_size));
        bool all_workers_idle = true;
        for (int32_t i = 0; i < group_size; ++i) {
            const int32_t worker_id = s.target_worker_id(i);
            WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
            if (worker == nullptr) {
                throw std::runtime_error("Scheduler::dispatch_next_level_group: invalid target worker");
            }
            if (!result.reserved_worker_ids.insert(worker_id).second) {
                throw std::runtime_error("Scheduler::dispatch_next_level_group: duplicate target worker");
            }
            // A free lane with no request frame behind it cannot carry this
            // member's publication, so it counts as busy here. Treating it as
            // idle would claim the whole group and fail the member that found
            // no transport.
            const bool worker_idle = worker->can_dispatch();
            if (!worker_idle) {
                all_workers_idle = false;
                result.busy_target_worker_ids.push_back(worker_id);
            }
            workers.push_back(worker);
        }
        const auto bytes = s.remote_sidecar_for(0).stage_bytes;
        if (!all_workers_idle || stage_budget_busy(bytes)) {
            for (size_t i = 0; i < workers.size(); ++i) {
                TaskSlot single_head = INVALID_SLOT;
                const int32_t worker_id = s.target_worker_id(static_cast<int32_t>(i));
                if (std::find(result.busy_target_worker_ids.begin(), result.busy_target_worker_ids.end(), worker_id) !=
                    result.busy_target_worker_ids.end())
                    continue;
                const bool has_queued_single =
                    run_snapshot ?
                        cfg_.ready_next_level_queues->try_front_single(worker_id, *run_snapshot, single_head) :
                        cfg_.ready_next_level_queues->try_front_single(worker_id, single_head);
                if (!has_queued_single) continue;
                result.idle_queued_target_worker_ids.push_back(worker_id);
                result.idle_queued_single_head_slots.push_back(single_head);
            }
            return result;
        }

        // The head was observed before the worker checks above, so a run
        // cancelling in that window can consume the slot and erase its whole
        // partition. That is legal, and throwing here would end the process:
        // this runs on the scheduler thread, which has no handler.
        if (!cfg_.ready_next_level_queues->pop_group_if_front(run_snapshot, slot)) return {};

        PreparedGroupVectors prepared = prepare_group_vectors(s, group_size, GroupMemberState::RUNNING);
        if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
        {
            std::lock_guard<std::mutex> lk(s.group_mu);
            if (!claim_for_dispatch(s)) continue;
            commit_group_vectors_locked(s, prepared);
            reset_group_state_locked(s, GroupMemberState::RUNNING);
            // Hold even an inline peer until all members have staged their inputs.
            if (bytes) staged_bytes_.fetch_add(bytes);
            if (s.remote_sidecar_for(0).prepare_host) s.pending_host_prepares = group_size;
        }
        bool cohort_group = group_size >= 2;
        for (int32_t i = 0; i < group_size && cohort_group; ++i) {
            cohort_group = use_active_cohort_prepare(run_snapshot, workers[static_cast<size_t>(i)]);
        }
        // A claimed group publishes every member; freeze gates the next TaskSlot.
        for (int32_t i = 0; i < group_size; ++i) {
            dispatch_claimed(
                workers[static_cast<size_t>(i)], WorkerDispatch{slot, i}, /*prepared=*/false,
                /*active_prepare=*/cohort_group
            );
        }
    }
    return {};
}

void Scheduler::update_reservation_stall(const NextLevelGroupDispatchResult &dispatch_result) {
    if (dispatch_result.blocked_group_slot == INVALID_SLOT || dispatch_result.idle_queued_target_worker_ids.empty()) {
        reservation_stall_episode_.reset();
        return;
    }

    const auto now = std::chrono::steady_clock::now();
    if (!reservation_stall_episode_.has_value() ||
        reservation_stall_episode_->group_slot != dispatch_result.blocked_group_slot) {
        reservation_stall_episode_ = ReservationStallEpisode{dispatch_result.blocked_group_slot, now, false};
    }

    ReservationStallEpisode &episode = *reservation_stall_episode_;
    if (episode.reported || now < episode.started_at + cfg_.reservation_stall_warn_after) return;

    if (cfg_.reservation_stall_sink != nullptr) {
        const ReservationStallDiagnostic diagnostic{
            dispatch_result.blocked_group_slot,
            dispatch_result.busy_target_worker_ids.data(),
            dispatch_result.busy_target_worker_ids.size(),
            dispatch_result.idle_queued_target_worker_ids.data(),
            dispatch_result.idle_queued_single_head_slots.data(),
            dispatch_result.idle_queued_target_worker_ids.size(),
        };
        cfg_.reservation_stall_sink(cfg_.reservation_stall_sink_context, diagnostic);
    }
    episode.reported = true;
}

std::optional<std::chrono::steady_clock::time_point> Scheduler::reservation_stall_deadline() const {
    if (!reservation_stall_episode_.has_value() || reservation_stall_episode_->reported) return std::nullopt;
    return reservation_stall_episode_->started_at + cfg_.reservation_stall_warn_after;
}

bool Scheduler::dispatch_next_level_singles(
    const std::unordered_set<int32_t> &reserved_worker_ids, const std::optional<RunId> &run_snapshot,
    bool verify_group_barrier
) {
    for (int32_t worker_id : cfg_.ready_next_level_queues->worker_ids()) {
        if (opretry_frozen()) return false;
        if (reserved_worker_ids.find(worker_id) != reserved_worker_ids.end()) continue;

        WorkerThread *worker = cfg_.manager->get_worker_by_id(WorkerType::NEXT_LEVEL, worker_id);
        if (worker == nullptr) {
            throw std::runtime_error(
                "Scheduler::dispatch_next_level_singles: unknown worker id " + std::to_string(worker_id)
            );
        }
        // Lane and transport together: a task is claimed only against a worker
        // that can publish it. The frames come back as the child acknowledges
        // them, so a worker skipped here is asked again next round.
        if (!worker->can_dispatch()) continue;

        TaskSlot slot;
        auto *queues = cfg_.ready_next_level_queues;
        while (run_snapshot ? queues->try_front_single(worker_id, *run_snapshot, slot) :
                              queues->try_front_single(worker_id, slot)) {
            TaskSlotState &s = *cfg_.ring->slot_state(slot);
            if (s.state.load(std::memory_order_acquire) != TaskState::READY) {
                queues->pop_single_if_front(worker_id, run_snapshot, slot);
                continue;
            }
            if (run_snapshot && s.run_id != *run_snapshot) break;
            if (verify_group_barrier && (run_snapshot ? !queues->groups_empty(*run_snapshot) : !queues->groups_empty()))
                return true;
            if (s.worker_type != WorkerType::NEXT_LEVEL || s.is_group() || s.target_worker_id(0) != worker_id) {
                throw std::runtime_error("Scheduler::dispatch_next_level_singles: misrouted task slot");
            }
            const auto bytes = s.remote_sidecar_for(0).stage_bytes;
            if (stage_budget_busy(bytes) || !queues->pop_single_if_front(worker_id, run_snapshot, slot)) break;
            if (cfg_.before_claim_cb) cfg_.before_claim_cb(slot);
            if (!claim_for_dispatch(s)) continue;
            if (bytes) staged_bytes_.fetch_add(bytes);
            dispatch_claimed(
                worker, WorkerDispatch{slot, 0}, /*prepared=*/false,
                /*active_prepare=*/use_active_cohort_prepare(run_snapshot, worker)
            );
            break;
        }
    }
    return false;
}
