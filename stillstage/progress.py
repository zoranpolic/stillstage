"""A live one-line progress display on stderr for long cuts.

Shown only when stderr is a terminal (or STILLSTAGE_PROGRESS=1); STILLSTAGE_PROGRESS=0 turns it off. It never
writes to stdout, so scripts that read the final result line are unaffected.
"""
import os
import sys
import threading
import time

_lock = threading.Lock()
_state = {'active': False, 'counts': {}, 'totals': {}, 'stage': '', 'last': 0.0, 'start': 0.0, 'shown': False}


def enabled():
    flag = os.environ.get('STILLSTAGE_PROGRESS', '').strip()
    if flag == '0':
        return False
    if flag == '1':
        return True
    try:
        return sys.stderr.isatty()
    except Exception:
        return False


def start(**totals):
    with _lock:
        _state.update(active=enabled(), counts={k: 0 for k in totals}, totals=dict(totals), stage='',
                      last=0.0, start=time.monotonic(), shown=False)
    _draw(force=True)


def total(name, value):
    with _lock:
        _state['totals'][name] = value
        _state['counts'].setdefault(name, 0)
    _draw()


def tick(name, n=1):
    with _lock:
        if not _state['active']:
            return
        _state['counts'][name] = _state['counts'].get(name, 0) + n
    _draw()


def stage(text):
    with _lock:
        _state['stage'] = text
    _draw(force=True)


def _line():
    parts = [f"{k} {_state['counts'].get(k, 0)}/{t}" for k, t in _state['totals'].items() if t]
    if _state['stage']:
        parts.append(_state['stage'])
    return f"stillstage {time.monotonic() - _state['start']:5.0f} s  " + '  '.join(parts)


def _draw(force=False):
    with _lock:
        if not _state['active']:
            return
        now = time.monotonic()
        if not force and now - _state['last'] < 0.2:
            return
        _state['last'] = now
        text = _line()
        _state['shown'] = True
    try:
        sys.stderr.write('\r\033[K' + text)
        sys.stderr.flush()
    except Exception:
        pass


def done():
    with _lock:
        shown, _state['active'] = _state['shown'], False
    if shown:
        try:
            sys.stderr.write('\r\033[K')
            sys.stderr.flush()
        except Exception:
            pass
