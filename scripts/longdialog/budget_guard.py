"""Plan/arm a separate AutoDL instance shutdown watchdog. Default is dry-run.

Use the provider GPU billing start, not the training start. Prior charges must
have a conservative explicit upper bound. This estimates fees; actual billing
and the provider's stopped state still require verification.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def session_seconds(*, phase_cap, prior_charge_bound, session_cap, hourly_price,
                    billing_started_at, now, shutdown_margin=300):
    values = (phase_cap, prior_charge_bound, session_cap, hourly_price,
              billing_started_at, now, shutdown_margin)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('all budget values must be explicit finite numbers')
    if (phase_cap <= 0 or prior_charge_bound < 0 or session_cap <= 0 or hourly_price <= 0
            or shutdown_margin < 0 or billing_started_at > now
            or session_cap > phase_cap - prior_charge_bound):
        raise ValueError('invalid or over-allocated phase budget')
    remaining = session_cap / hourly_price * 3600 - (now - billing_started_at) - shutdown_margin
    if remaining <= 0:
        raise ValueError('session allowance already exhausted')
    return remaining


def wait_until_deadline(deadline, *, clock=time.monotonic, sleep=time.sleep, shutdown,
                        notify_at=None, notify=None, acknowledged=None):
    """Wait for a hard deadline, optionally notifying a backup owner first.

    An acknowledgement can request an earlier shutdown, but never extends the
    deadline. Monitoring exceptions propagate without requesting a premature
    shutdown; the caller must report the watchdog failure and restore monitoring.
    """
    notified = notify_at is None
    while True:
        now = clock()
        if now >= deadline:
            shutdown()
            return 'deadline'
        if not notified and now >= notify_at:
            notify()
            notified = True
        if notified and acknowledged is not None and acknowledged():
            shutdown()
            return 'acknowledged'
        sleep(min(1.0, deadline - now, max(0.001, (notify_at - now) if not notified else deadline - now)))


def request_shutdown(*, log, run=subprocess.run, sleep=time.sleep):
    def event(entry):
        try:
            log(entry)
        except Exception as exc:
            # An unavailable disk/journal must not prevent the provider request.
            try:
                print(f'watchdog journal failed: {type(exc).__name__}', file=sys.stderr, flush=True)
            except Exception:
                pass  # stderr can share the same full disk as the journal.

    for attempt in range(1, 4):
        event({'event': 'shutdown_requested', 'attempt': attempt, 'at_unix': time.time()})
        try:
            # AutoDL's script is a text file without a shebang; invoke bash
            # explicitly so subprocess does not fail with ENOEXEC.
            completed = run(['/bin/bash', '/usr/bin/shutdown'], check=False, timeout=10)
            event({'event': 'shutdown_command_returned', 'attempt': attempt,
                   'returncode': completed.returncode, 'provider_stopped_verified': False,
                   'at_unix': time.time()})
            if completed.returncode == 0:
                return
        except (OSError, subprocess.TimeoutExpired) as exc:
            event({'event': 'shutdown_request_failed', 'attempt': attempt,
                   'error': type(exc).__name__, 'at_unix': time.time()})
        if attempt < 3:
            sleep(attempt)
    event({'event': 'shutdown_failed', 'provider_stopped_verified': False,
           'at_unix': time.time()})
    raise RuntimeError('all three provider shutdown requests failed; instance stop must be verified externally')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', required=True)
    parser.add_argument('--phase', choices=('pilot', '8k'), required=True)
    parser.add_argument('--prior-charge-bound', type=float, required=True)
    parser.add_argument('--session-cap', type=float, required=True)
    parser.add_argument('--billing-started-at', type=float, required=True, help='Unix UTC seconds of GPU billing start')
    parser.add_argument('--shutdown-margin', type=float, default=300)
    parser.add_argument('--output', required=True, help='Exclusive-create JSONL journal when armed')
    parser.add_argument('--backup-notice', help='Exclusive-create notice file for the backup owner')
    parser.add_argument('--backup-ack', help='Owner-created file acknowledging completed backup')
    parser.add_argument('--backup-window', type=float, default=300,
                        help='Seconds before the hard shutdown deadline to post the notice')
    parser.add_argument('--instance-root', default='/root/autodl-tmp/RetNet')
    parser.add_argument('--arm', action='store_true', help='Linux AutoDL only; actually request instance shutdown at deadline')
    args = parser.parse_args(argv)
    if bool(args.backup_notice) != bool(args.backup_ack):
        raise ValueError('--backup-notice and --backup-ack must be supplied together')
    if args.backup_window <= 0 or not math.isfinite(args.backup_window):
        raise ValueError('--backup-window must be a positive finite number')
    ledger = json.loads(Path(args.ledger).read_text(encoding='utf-8'))
    cap = ledger['phase_caps']['pilot_cumulative' if args.phase == 'pilot' else '8k_cumulative']
    if not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap > ledger['total_cap']:
        raise ValueError('phase ceiling exceeds total authorization')
    anchor_monotonic = time.monotonic()
    now = time.time()
    seconds = session_seconds(phase_cap=cap, prior_charge_bound=args.prior_charge_bound,
        session_cap=args.session_cap, hourly_price=ledger['price_cny_per_dual_instance_hour'],
        billing_started_at=args.billing_started_at, now=now, shutdown_margin=args.shutdown_margin)
    record = {'phase': args.phase, 'phase_cap_cny': cap, 'session_cap_cny': args.session_cap,
              'prior_charge_upper_bound_cny': args.prior_charge_bound,
              'hourly_price_cny': ledger['price_cny_per_dual_instance_hour'],
              'billing_started_at_unix': args.billing_started_at, 'armed_at_unix': now,
              'shutdown_request_at_unix': now + seconds, 'shutdown_margin_seconds': args.shutdown_margin,
              'estimated_remaining_seconds': seconds, 'actual_billing_verified': False,
              'provider_stopped_verified': False, 'armed': args.arm, 'pid': os.getpid()}
    if not args.arm:
        print(json.dumps(record), flush=True)
        return 0
    # Never run a shutdown command on the user's Windows workstation or another cwd.
    if (sys.platform != 'linux' or Path.cwd().resolve() != Path(args.instance_root).resolve()
            or not Path('/usr/bin/shutdown').is_file() or not os.access('/usr/bin/shutdown', os.X_OK)):
        raise RuntimeError('arming requires the explicit Linux instance root and /usr/bin/shutdown')
    if args.shutdown_margin < 60:
        raise ValueError('armed shutdown requires at least 60 seconds of billing margin')
    if args.backup_notice:
        notice_path, ack_path = Path(args.backup_notice), Path(args.backup_ack)
        if notice_path.resolve() == ack_path.resolve() or notice_path.exists() or ack_path.exists():
            raise RuntimeError('backup notice/ack paths must be distinct and not already exist')
        if args.backup_window >= seconds:
            raise ValueError('backup window must fit inside the remaining session allowance')
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'watchdog interrupted by signal {signum}')

    # Keep the original accounting anchor: validation/I/O must consume allowance.
    deadline = anchor_monotonic + seconds
    with Path(args.output).open('x', encoding='utf-8', newline='\n') as journal:
        def log(entry):
            journal.write(json.dumps(entry) + '\n')
            journal.flush()
            os.fsync(journal.fileno())

        def shutdown():
            # Official AutoDL command; fixed argument vector, no shell interpolation.
            request_shutdown(log=log)

        def notify_backup():
            notice = {'event': 'backup_notice', 'deadline_unix': now + seconds,
                      'ack_path': str(ack_path), 'at_unix': time.time()}
            with notice_path.open('x', encoding='utf-8') as notice_file:
                notice_file.write(json.dumps(notice) + '\n')
                notice_file.flush()
                os.fsync(notice_file.fileno())
            log({'event': 'backup_notice_posted', 'ack_path': str(ack_path),
                 'at_unix': time.time()})

        try:
            signal.signal(signal.SIGTERM, interrupted)
            log({'event': 'armed', **record})
            print(json.dumps(record), flush=True)
        except BaseException:
            # Startup/monitoring failures must not be misreported as a budget
            # deadline. Surface the failure for the owner to recover explicitly.
            raise
        if args.backup_notice:
            wait_until_deadline(deadline, shutdown=shutdown,
                notify_at=deadline - args.backup_window, notify=notify_backup,
                acknowledged=ack_path.exists)
        else:
            wait_until_deadline(deadline, shutdown=shutdown)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
