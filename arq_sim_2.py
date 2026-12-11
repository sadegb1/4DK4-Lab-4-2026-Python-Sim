"""Two-link ARQ simulator with a shared data channel and slotted-ALOHA reservations.

Times are in ms. tm is the reservation-minislot duration; td is the data-frame
transmission time. wr=1 gives GBN and ws=wr=1 gives Stop-and-Wait; wr>1 gives SR.
Each data frame, including a retransmission, must first win a reservation.
Granted frames join a shared FIFO queue and start at the next td-sized data
slot boundary. ACKs use dedicated reverse paths and retain propagation delay.

Examples:
  python arq_sim_2.py --trace --num_packets 4 --ws 4 --wr 1
  python arq_sim_2.py --sweep ws --values 1 2 4 8 11 14 --plot fig.png
  python arq_sim_2.py --sweep num_packets --values 10 20 50 --reservation_mode scheduled
"""
import argparse
import heapq
import random
from collections import deque

TX_END, DATA_ARRIVAL, ACK_ARRIVAL, TIMEOUT, RESERVATION_RESULT, DATA_SLOT_START, RESERVATION_SLOT = range(7)
LINK_IDS = (1, 2)
METRIC_LABELS = {
    "efficiency": "Shared data-channel efficiency",
    "throughput_link_1": "Link 1 normalized throughput",
    "throughput_link_2": "Link 2 normalized throughput",
    "elapsed_ms": "Elapsed simulation or completion time (ms)",
    "attempts_per_packet": "Avg. data transmission attempts per delivered frame",
    "mean_delay_link_1": "Link 1 mean delay from ARQ eligibility (ms)",
    "mean_delay_link_2": "Link 2 mean delay from ARQ eligibility (ms)",
}


def simulate(tm=1.0, td=2.0, ws=11, wr=1, data_error_prob=0.0, ack_error_prob=0.0,
             num_packets=None, timeout_ms=15.0, propagation_delay_ms=5.0,
             seed=400315188, run_length_ms=5e4, forced_losses=(), trace=False,
             reservation_backoff_max=5, reservation_mode="slotted-aloha"):
    """Simulate two ARQ links sharing one forward channel.

    Finite transfers send num_packets frames per link; otherwise both links
    are backlogged for run_length_ms. A newly eligible frame attempts in the
    next reservation minislot. After a collision, each contender retries after
    a uniformly random delay of 1 through reservation_backoff_max minislots.
    A successful reservation joins the shared FIFO queue; transmission begins
    at the next td-sized data-slot boundary. An outstanding request or
    data-channel queue entry is not duplicated after a timeout.
    """
    if ws < 1 or wr < 1:
        raise ValueError("ws and wr must be positive")
    if num_packets is not None and num_packets < 1:
        raise ValueError("num_packets must be positive")
    if tm <= 0 or td <= 0 or timeout_ms <= 0:
        raise ValueError("tm, td, and timeout_ms must be positive")
    if propagation_delay_ms < 0:
        raise ValueError("propagation_delay_ms must be nonnegative")
    if num_packets is None and run_length_ms <= 0:
        raise ValueError("run_length_ms must be positive for backlogged sources")
    if not 0 <= data_error_prob < 1 or not 0 <= ack_error_prob < 1:
        raise ValueError("data and ACK error probabilities must be in [0, 1)")
    if reservation_backoff_max < 2:
        raise ValueError("reservation_backoff_max must be at least 2")
    if reservation_mode not in ("slotted-aloha", "scheduled"):
        raise ValueError("reservation_mode must be 'slotted-aloha' or 'scheduled'")

    random_generator = random.Random(seed)
    forced_losses = set(forced_losses)
    event_queue = []
    reservation_queues = {link_id: deque() for link_id in LINK_IDS}
    pending_access = {link_id: set() for link_id in LINK_IDS}
    retry_at_slot = {}
    data_queue = deque()
    data_channel_busy = False
    total_transmissions = 0
    reservation_successes = 0
    reservation_collisions = 0
    reservation_idle_slots = 0

    links = {
        link_id: {
            "oldest_unacked": 0,
            "next_new_seq": 0,
            "acked_above_oldest": set(),
            "last_tx_end_time": {},
            "tx_count_per_seq": {},
            "next_expected": 0,
            "out_of_order_buffer": set(),
            "delivered": 0,
            "accumulated_delay": 0.0,
            "eligible_time": {},
        }
        for link_id in LINK_IDS
    }

    def is_acknowledged(link_id, seq):
        link = links[link_id]
        return seq < link["oldest_unacked"] or seq in link["acked_above_oldest"]

    def request_reservation(link_id, seq, reason, now):
        if is_acknowledged(link_id, seq) or seq in pending_access[link_id]:
            return
        pending_access[link_id].add(seq)
        reservation_queues[link_id].append((seq, reason))

    def fill_send_window(link_id, now):
        link = links[link_id]
        while link["next_new_seq"] < link["oldest_unacked"] + ws:
            seq = link["next_new_seq"]
            if num_packets is not None and seq >= num_packets:
                break
            link["next_new_seq"] += 1
            link["eligible_time"][seq] = now
            request_reservation(link_id, seq, "new", now)

    def clean_pending_requests():
        for link_id, queue in reservation_queues.items():
            for seq in tuple(pending_access[link_id]):
                if is_acknowledged(link_id, seq):
                    pending_access[link_id].discard(seq)
                    retry_at_slot.pop((link_id, seq), None)
            valid = [(seq, reason) for seq, reason in queue
                     if not is_acknowledged(link_id, seq)]
            queue.clear()
            queue.extend(valid)

    def start_next_data_transmission(now):
        nonlocal data_channel_busy
        while not data_channel_busy and data_queue:
            link_id, seq, reason = data_queue.popleft()
            if is_acknowledged(link_id, seq):
                pending_access[link_id].discard(seq)
                continue
            data_channel_busy = True
            if trace:
                print(f"{now:8.3f}  link {link_id} starts data tx seq {seq} ({reason})")
            heapq.heappush(
                event_queue,
                (now + td, TX_END, link_id, seq, 0),
            )

    for link_id in LINK_IDS:
        fill_send_window(link_id, 0.0)
    heapq.heappush(event_queue, (0.0, DATA_SLOT_START, -1, 0, 0))
    heapq.heappush(event_queue, (0.0, RESERVATION_SLOT, 0, 0, 0))

    now = 0.0
    while event_queue:
        now, event_type, link_id, seq, detail = heapq.heappop(event_queue)
        if num_packets is None and now > run_length_ms:
            break

        if event_type == TX_END:
            data_channel_busy = False
            link = links[link_id]
            pending_access[link_id].discard(seq)
            total_transmissions += 1
            attempt = link["tx_count_per_seq"][seq] = (
                link["tx_count_per_seq"].get(seq, 0) + 1
            )
            link["last_tx_end_time"][seq] = now
            forced_loss = (
                f"{link_id}:{seq}:{attempt}" in forced_losses
                or f"{seq}:{attempt}" in forced_losses
            )
            data_lost = forced_loss or random_generator.random() < data_error_prob
            if trace:
                status = "LOST" if data_lost else "ok"
                print(f"{now:8.3f}  link {link_id} end tx seq {seq} "
                      f"(attempt {attempt}): {status}")
            if not data_lost:
                heapq.heappush(
                    event_queue,
                    (now + propagation_delay_ms, DATA_ARRIVAL, link_id, seq, 0),
                )
            heapq.heappush(
                event_queue,
                (now + timeout_ms, TIMEOUT, link_id, seq, now),
            )

        elif event_type == DATA_ARRIVAL:
            link = links[link_id]
            next_expected = link["next_expected"]
            if seq >= next_expected + wr:
                if trace:
                    print(f"{now:8.3f}  link {link_id} rx seq {seq}: "
                          "outside receive window, discarded, no ACK")
            else:
                is_duplicate = seq < next_expected
                if not is_duplicate:
                    link["out_of_order_buffer"].add(seq)
                while link["next_expected"] in link["out_of_order_buffer"]:
                    delivered_seq = link["next_expected"]
                    link["out_of_order_buffer"].remove(delivered_seq)
                    link["next_expected"] += 1
                    link["delivered"] += 1
                    link["accumulated_delay"] += (
                        now - link["eligible_time"][delivered_seq]
                    )

                ack_sent = random_generator.random() >= ack_error_prob
                if trace:
                    result = "sent" if ack_sent else "LOST"
                    kind = "duplicate" if is_duplicate else "accepted"
                    print(f"{now:8.3f}  link {link_id} rx seq {seq} ({kind}), "
                          f"N(R)={link['next_expected']}, ACK {result}")
                if ack_sent:
                    heapq.heappush(
                        event_queue,
                        (now + propagation_delay_ms, ACK_ARRIVAL, link_id, seq,
                         link["next_expected"]),
                    )

        elif event_type == ACK_ARRIVAL:
            link = links[link_id]
            link["oldest_unacked"] = max(link["oldest_unacked"], detail)
            link["acked_above_oldest"] = {
                acked_seq for acked_seq in link["acked_above_oldest"]
                if acked_seq >= link["oldest_unacked"]
            }
            if seq >= link["oldest_unacked"]:
                link["acked_above_oldest"].add(seq)
            while link["oldest_unacked"] in link["acked_above_oldest"]:
                link["acked_above_oldest"].remove(link["oldest_unacked"])
                link["oldest_unacked"] += 1
            if trace:
                print(f"{now:8.3f}  link {link_id} ACK(seq {seq}, N(R)={detail}) "
                      f"arrives, oldest_unacked={link['oldest_unacked']}")

            if num_packets is not None and all(
                link_state["oldest_unacked"] >= num_packets
                for link_state in links.values()
            ):
                break
            fill_send_window(link_id, now)

        elif event_type == TIMEOUT:
            link = links[link_id]
            timer_is_stale = (
                link["last_tx_end_time"].get(seq) != detail
                or is_acknowledged(link_id, seq)
            )
            if not timer_is_stale:
                link["last_tx_end_time"].pop(seq, None)
                if seq in pending_access[link_id]:
                    if trace:
                        print(f"{now:8.3f}  link {link_id} timeout seq {seq} "
                              "while waiting for MAC/data access; existing request retained")
                elif wr == 1:
                    if trace:
                        recovery = (
                            "Stop-and-Wait retries its outstanding frame"
                            if ws == 1
                            else "Go-Back-N retransmits outstanding frames"
                        )
                        print(f"{now:8.3f}  link {link_id} TIMEOUT seq {seq}: {recovery}")
                    for retry_seq in range(link["oldest_unacked"],
                                           link["next_new_seq"]):
                        link["last_tx_end_time"].pop(retry_seq, None)
                        if not is_acknowledged(link_id, retry_seq):
                            request_reservation(
                                link_id, retry_seq, "retransmission", now
                            )
                else:
                    if trace:
                        print(f"{now:8.3f}  link {link_id} TIMEOUT seq {seq}: "
                              "Selective Repeat retries this frame")
                    request_reservation(link_id, seq, "retransmission", now)

        elif event_type == RESERVATION_RESULT:
            contenders = detail
            if len(contenders) == 1:
                granted_link, granted_seq, reason = contenders[0]
                retry_at_slot.pop((granted_link, granted_seq), None)
                data_queue.append((granted_link, granted_seq, reason))
                reservation_successes += 1
                if trace:
                    print(f"{now:8.3f}  reservation minislot {seq + 1}: "
                          f"link {granted_link} succeeds for seq {granted_seq}")
            elif len(contenders) > 1:
                reservation_collisions += 1
                if trace:
                    print(f"{now:8.3f}  reservation minislot {seq + 1}: "
                          f"collision between links "
                          f"{[link_id for link_id, _, _ in contenders]}")
                for contender, request_seq, reason in contenders:
                    reservation_queues[contender].appendleft(
                        (request_seq, reason)
                    )
                    backoff = random_generator.randint(
                        1, reservation_backoff_max
                    )
                    retry_at_slot[(contender, request_seq)] = (
                        seq + backoff + 1
                    )
                    if trace:
                        print(f"{now:8.3f}  link {contender} backs off "
                              f"{backoff} minislot(s), retries at minislot "
                              f"{seq + backoff + 2}")
            else:
                reservation_idle_slots += 1
                if trace:
                    print(f"{now:8.3f}  reservation minislot {seq + 1}: idle")

        elif event_type == RESERVATION_SLOT:
            clean_pending_requests()
            if reservation_mode == "scheduled":
                assigned_link = LINK_IDS[seq % len(LINK_IDS)]
                if trace:
                    for candidate in LINK_IDS:
                        if not reservation_queues[candidate]:
                            continue
                        request_seq = reservation_queues[candidate][0][0]
                        if candidate == assigned_link:
                            print(f"{now:8.3f}  reservation minislot {seq + 1}: "
                                  f"link {candidate} attempts reservation for seq {request_seq} "
                                  "(scheduled)")
                candidates = (
                    [assigned_link] if reservation_queues[assigned_link] else []
                )
            else:
                candidates = list(LINK_IDS)

            attempts = []
            for candidate in candidates:
                if not reservation_queues[candidate]:
                    continue
                request_seq, reason = reservation_queues[candidate][0]
                retry_slot = retry_at_slot.get((candidate, request_seq))
                if retry_slot is not None and seq < retry_slot:
                    continue
                reservation_queues[candidate].popleft()
                attempts.append((candidate, request_seq, reason))
                if reservation_mode == "slotted-aloha" and trace:
                    action = (
                        f"retries reservation for seq {request_seq} "
                        "(backoff expired)"
                        if retry_slot is not None
                        else f"attempts reservation for seq {request_seq}"
                    )
                    print(f"{now:8.3f}  reservation minislot {seq + 1}: "
                          f"link {candidate} {action}")

            heapq.heappush(
                event_queue,
                (now + tm, RESERVATION_RESULT, 0, seq, tuple(attempts)),
            )
            heapq.heappush(
                event_queue,
                (now + tm, RESERVATION_SLOT, 0, seq + 1, 0),
            )

        elif event_type == DATA_SLOT_START:
            start_next_data_transmission(now)
            heapq.heappush(
                event_queue,
                (now + td, DATA_SLOT_START, -1, 0, 0),
            )

    elapsed_ms = now if num_packets is not None else run_length_ms
    if elapsed_ms <= 0:
        elapsed_ms = run_length_ms
    throughputs = {
        link_id: links[link_id]["delivered"] * td / elapsed_ms
        for link_id in LINK_IDS
    }
    delivered_total = sum(links[link_id]["delivered"] for link_id in LINK_IDS)
    result = {
        "elapsed_ms": elapsed_ms,
        "throughput_link_1": throughputs[1],
        "throughput_link_2": throughputs[2],
        "efficiency": sum(throughputs.values()),
        "attempts_per_packet": total_transmissions / max(delivered_total, 1),
        "reservation_successes": reservation_successes,
        "reservation_collisions": reservation_collisions,
        "reservation_idle_slots": reservation_idle_slots,
        "mean_delay_link_1": (
            links[1]["accumulated_delay"] / max(links[1]["delivered"], 1)
        ),
        "mean_delay_link_2": (
            links[2]["accumulated_delay"] / max(links[2]["delivered"], 1)
        ),
    }
    return result


def run_averaged(seeds, **params):
    results = [simulate(seed=seed, **params) for seed in seeds]
    return {
        metric: sum(result[metric] for result in results) / len(results)
        for metric in results[0]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ws", type=int, default=11,
                        help="sender window (x-axis if swept)")
    parser.add_argument("--wr", type=int, nargs="+", default=[3, 6, 11],
                        help="one SR curve per receive-window value")
    parser.add_argument("--tm", type=float, default=1.0,
                        help="reservation minislot duration in ms")
    parser.add_argument("--td", type=float, default=2.0,
                        help="data-frame transmission time in ms")
    parser.add_argument("--data_error_prob", type=float, default=0.0,
                        help="data packet error probability")
    parser.add_argument("--ack_error_prob", type=float, default=0.0,
                        help="ACK error probability")
    parser.add_argument("--timeout_ms", type=float, default=15.0,
                        help="ARQ timeout in milliseconds")
    parser.add_argument("--num_packets", type=int,
                        help="finite packets per link (default: backlogged)")
    parser.add_argument("--run_length_ms", type=float, default=5e4,
                        help="observation interval for backlogged sources")
    parser.add_argument("--propagation_delay_ms", type=float, default=5.0,
                        help="one-way propagation delay in milliseconds")
    parser.add_argument("--reservation_backoff_max", type=int, default=5,
                        help="maximum random retry backoff in minislots (minimum is 1)")
    parser.add_argument("--reservation_mode", choices=["slotted-aloha", "scheduled"],
                        default="slotted-aloha",
                        help="slotted ALOHA or collision-free alternating baseline")
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[400315188, 400381481, 400385757],
                        help="random seeds; include a group member's student ID")
    parser.add_argument("--sweep", choices=[
        "ws", "data_error_prob", "ack_error_prob", "timeout_ms", "num_packets",
        "tm", "td", "reservation_backoff_max",
    ], help="parameter to sweep")
    parser.add_argument("--values", type=float, nargs="+",
                        help="x-axis values for --sweep")
    parser.add_argument("--forced_losses", nargs="*", default=[],
                        help="loss selectors: sender:seq:attempt (or legacy seq:attempt)")
    parser.add_argument("--trace", action="store_true",
                        help="print event traces for each protocol curve")
    parser.add_argument("--plot", help="save plots using this filename prefix")
    args = parser.parse_args()
    if args.sweep == "num_packets" and not args.values and args.num_packets is None:
        parser.error("--sweep num_packets requires --values or --num_packets")

    fixed_params = dict(
        ws=args.ws,
        data_error_prob=args.data_error_prob,
        ack_error_prob=args.ack_error_prob,
        timeout_ms=args.timeout_ms,
        num_packets=args.num_packets,
        run_length_ms=args.run_length_ms,
        forced_losses=args.forced_losses,
        tm=args.tm,
        td=args.td,
        propagation_delay_ms=args.propagation_delay_ms,
        reservation_backoff_max=args.reservation_backoff_max,
        reservation_mode=args.reservation_mode,
    )
    curves = {
        "S&W": dict(ws=1, wr=1),
        "GBN": dict(wr=1),
        **{f"SR Wr={window}": dict(wr=window) for window in args.wr},
    }
    if args.trace:
        for curve_name, curve_params in curves.items():
            print(f"\n{curve_name}")
            simulate(
                **{**fixed_params, **curve_params},
                seed=args.seeds[0],
                trace=True,
            )
        raise SystemExit

    sweep_name = args.sweep or "ws"
    default_value = getattr(args, sweep_name) if args.sweep else args.ws
    x_values = args.values or [default_value]
    if sweep_name in ("ws", "num_packets", "reservation_backoff_max"):
        x_values = [int(value) for value in x_values]

    results = {
        name: [
            run_averaged(
                args.seeds,
                **{**fixed_params, sweep_name: value, **curve_params},
            )
            for value in x_values
        ]
        for name, curve_params in curves.items()
    }
    metrics = (
        "throughput_link_1",
        "throughput_link_2",
        "efficiency",
        "attempts_per_packet",
        "mean_delay_link_1",
        "mean_delay_link_2",
        "elapsed_ms",
    )
    for metric in metrics:
        print(f"\n{METRIC_LABELS[metric]} (x = {sweep_name}, {len(args.seeds)} seeds)")
        print(f"{'x':<12}" + "".join(f"{name:<16}" for name in curves))
        for index, value in enumerate(x_values):
            print(
                f"{value:<12}"
                + "".join(
                    f"{results[name][index][metric]:<16.4f}"
                    for name in curves
                )
            )
        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.figure()
            markers = "osD^vx+*"
            for index, name in enumerate(curves):
                plt.plot(
                    x_values,
                    [result[metric] for result in results[name]],
                    markers[index % len(markers)],
                    label=name,
                )
            plt.xlabel(sweep_name)
            plt.ylabel(METRIC_LABELS[metric])
            plt.grid(True)
            plt.legend()
            plt.savefig(f"{metric}_{args.plot}", dpi=150)
