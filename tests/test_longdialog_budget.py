import pytest

from scripts.longdialog.budget_guard import session_seconds, wait_until_deadline


def test_budget_accounts_for_prior_charge_bound_and_shutdown_margin():
    assert session_seconds(phase_cap=80, prior_charge_bound=5, session_cap=40,
                           hourly_price=16.72, billing_started_at=1000,
                           now=1300, shutdown_margin=300) == pytest.approx(8012.440191387559)


@pytest.mark.parametrize('changes', [
    {'session_cap': 76}, {'prior_charge_bound': None}, {'hourly_price': 0},
    {'phase_cap': float('nan')}, {'billing_started_at': 1400}, {'shutdown_margin': -1},
    {'now': 20000},
])
def test_invalid_or_exhausted_budget_cannot_arm(changes):
    args = dict(phase_cap=80, prior_charge_bound=5, session_cap=40, hourly_price=16.72,
                billing_started_at=1000, now=1300, shutdown_margin=300)
    with pytest.raises(ValueError):
        session_seconds(**{**args, **changes})


def test_watchdog_waits_on_monotonic_clock_then_requests_shutdown_once():
    now = [10.0]
    sleeps = []
    requests = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    wait_until_deadline(12.25, clock=lambda: now[0], sleep=sleep,
                        shutdown=lambda: requests.append(now[0]))
    assert now[0] == 12.25
    assert all(0 < n <= 1 for n in sleeps)
    assert requests == [12.25]


def test_interrupted_watchdog_does_not_request_premature_shutdown():
    calls = []

    def interrupted_sleep(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        wait_until_deadline(20, clock=lambda: 10, sleep=interrupted_sleep,
                            shutdown=lambda: calls.append('shutdown'))
    assert calls == []


def test_windows_cannot_arm_or_claim_watchdog_is_armed(tmp_path, monkeypatch, capsys):
    import json
    from scripts.longdialog import budget_guard

    ledger = tmp_path / 'budget.json'
    ledger.write_text(json.dumps({'phase_caps': {'pilot_cumulative': 80},
        'total_cap': 550, 'price_cny_per_dual_instance_hour': 16.72}), encoding='utf-8')
    monkeypatch.setattr(budget_guard.sys, 'platform', 'win32')
    monkeypatch.setattr(budget_guard.time, 'time', lambda: 1300)
    monkeypatch.setattr(budget_guard.subprocess, 'run', lambda *a, **k: pytest.fail('local shutdown attempted'))
    journal = tmp_path / 'watchdog.jsonl'
    with pytest.raises(RuntimeError, match='Linux'):
        budget_guard.main(['--ledger', str(ledger), '--phase', 'pilot', '--prior-charge-bound', '5',
            '--session-cap', '40', '--billing-started-at', '1000', '--output', str(journal), '--arm'])
    assert not journal.exists()
    assert '"armed": true' not in capsys.readouterr().out


@pytest.mark.parametrize('failure', ['nonzero', 'timeout'])
def test_shutdown_failures_retry_and_raise_after_final_attempt(failure):
    """A failed request must not silently end the only active watchdog."""
    import subprocess
    from types import SimpleNamespace
    from scripts.longdialog import budget_guard

    calls, events, sleeps = [], [], []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if failure == 'timeout':
            raise subprocess.TimeoutExpired(command, kwargs['timeout'])
        return SimpleNamespace(returncode=1)

    with pytest.raises(RuntimeError):
        budget_guard.request_shutdown(log=events.append, run=run, sleep=sleeps.append)
    assert len(calls) == 3
    assert all(command == ['/bin/bash', '/usr/bin/shutdown'] and kwargs['timeout'] == 10
               for command, kwargs in calls)
    assert sleeps == [1, 2]
    assert events, 'shutdown failures must leave journal evidence'


def test_shutdown_request_survives_both_journal_and_stderr_failure(monkeypatch):
    from types import SimpleNamespace
    from scripts.longdialog import budget_guard

    calls = []

    def broken_log(*args, **kwargs):
        raise OSError('disk full')

    monkeypatch.setattr(budget_guard, 'print', broken_log, raising=False)
    budget_guard.request_shutdown(log=broken_log,
        run=lambda *args, **kwargs: (calls.append(args), SimpleNamespace(returncode=0))[1],
        sleep=lambda _: pytest.fail('successful shutdown must not retry'))
    assert len(calls) == 1


def test_backup_notice_acknowledgement_requests_early_shutdown_within_deadline():
    now = [0.0]
    notices, requests = [], []

    def sleep(seconds):
        now[0] += seconds

    def acknowledge():
        return bool(notices) and now[0] >= 8

    outcome = wait_until_deadline(10, clock=lambda: now[0], sleep=sleep,
        shutdown=lambda: requests.append(now[0]), notify_at=5,
        notify=lambda: notices.append(now[0]), acknowledged=acknowledge)
    assert notices == [5]
    assert outcome == 'acknowledged'
    assert requests == [8]
    assert requests[0] < 10


def test_backup_ack_wait_never_extends_the_hard_deadline():
    now = [0.0]
    notices, requests = [], []

    def sleep(seconds):
        now[0] += seconds

    outcome = wait_until_deadline(8, clock=lambda: now[0], sleep=sleep,
        shutdown=lambda: requests.append(now[0]), notify_at=5,
        notify=lambda: notices.append(now[0]), acknowledged=lambda: False)
    assert notices == [5]
    assert outcome == 'deadline'
    assert requests == [8]


def test_shutdown_subprocess_uses_fixed_bash_argument_vector(monkeypatch):
    from types import SimpleNamespace
    from scripts.longdialog import budget_guard

    calls = []
    budget_guard.request_shutdown(log=lambda _: None,
        run=lambda command, **kwargs: (calls.append((command, kwargs)), SimpleNamespace(returncode=0))[1],
        sleep=lambda _: pytest.fail('successful shutdown must not retry'))
    assert calls == [(['/bin/bash', '/usr/bin/shutdown'], {'check': False, 'timeout': 10})]


def test_preflight_delay_does_not_extend_budget_deadline(monkeypatch, capsys):
    """Simulate the entire launch with no real platform, file or process actions."""
    import io
    import json
    from types import SimpleNamespace
    from scripts.longdialog import budget_guard

    ledger = {'phase_caps': {'pilot_cumulative': 80}, 'total_cap': 550,
              'price_cny_per_dual_instance_hour': 16.72}
    clock = {'wall': 1300.0, 'mono': 10.0}
    deadlines = []

    class Journal(io.StringIO):
        def fileno(self):
            return 999  # fsync is mocked; never an operating-system descriptor.

    journal = Journal()

    class FakePath:
        def __init__(self, value):
            self.value = value

        @classmethod
        def cwd(cls):
            return cls('/root/autodl-tmp/RetNet')

        def resolve(self):
            return self.value

        def read_text(self, **kwargs):
            return json.dumps(ledger)

        def is_file(self):
            clock['wall'] += 120
            clock['mono'] += 120
            return True

        def open(self, *args, **kwargs):
            assert args == ('x',)
            return journal

    def unexpected_shutdown(*args, **kwargs):
        pytest.fail('deadline calculation probe must never request real shutdown')

    monkeypatch.setattr(budget_guard, 'Path', FakePath)
    monkeypatch.setattr(budget_guard, 'sys', SimpleNamespace(platform='linux'))
    monkeypatch.setattr(budget_guard, 'os', SimpleNamespace(
        getpid=lambda: 999, access=lambda *args: True, X_OK=1, fsync=lambda fd: None))
    monkeypatch.setattr(budget_guard, 'signal', SimpleNamespace(SIGTERM=15, signal=lambda *args: None))
    monkeypatch.setattr(budget_guard, 'time', SimpleNamespace(
        time=lambda: clock['wall'], monotonic=lambda: clock['mono']))
    monkeypatch.setattr(budget_guard, 'subprocess', SimpleNamespace(run=unexpected_shutdown))
    monkeypatch.setattr(budget_guard, 'request_shutdown', unexpected_shutdown, raising=False)
    monkeypatch.setattr(budget_guard, 'wait_until_deadline',
                        lambda deadline, **kwargs: deadlines.append(deadline))

    assert budget_guard.main([
        '--ledger', 'in-memory-ledger', '--phase', 'pilot', '--prior-charge-bound', '5',
        '--session-cap', '40', '--billing-started-at', '1000',
        '--output', 'in-memory-journal', '--arm']) == 0
    expected_remaining = 40 / 16.72 * 3600 - (1300 - 1000) - 300
    assert deadlines == pytest.approx([10 + expected_remaining])
    record = json.loads(capsys.readouterr().out)
    assert record['shutdown_request_at_unix'] == pytest.approx(1300 + expected_remaining)
