"""Low-frequency telemetry and a live terminal dashboard; no extra packages."""
import ctypes
from datetime import datetime
import os
import shutil
import subprocess
import sys
import threading
import textwrap
import time


def duration(seconds):
    if seconds is None:
        return '--:--:--'
    seconds = max(0, int(seconds))
    return '{:02d}:{:02d}:{:02d}'.format(seconds//3600, seconds//60 % 60, seconds % 60)


def ram_mib():
    if os.name != 'nt':
        try:
            with open('/proc/self/statm') as source:
                return int(source.read().split()[1])*os.sysconf('SC_PAGE_SIZE')/1024**2
        except (OSError, ValueError):
            return None
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ('peak', 'working', 'quota_peak_paged',
            'quota_paged', 'quota_peak_nonpaged', 'quota_nonpaged', 'pagefile', 'peak_pagefile')]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(kernel.GetCurrentProcess()),
                                               ctypes.byref(counters), counters.cb):
        return counters.working/1024**2
    return None


def terminal_ansi():
    if not sys.stdout.isatty():
        return False
    if os.name != 'nt':
        return True
    kernel = ctypes.windll.kernel32
    kernel.GetStdHandle.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.GetStdHandle(-11))
    mode = ctypes.c_ulong()
    return bool(kernel.GetConsoleMode(handle, ctypes.byref(mode)) and
                kernel.SetConsoleMode(handle, mode.value | 4))


class LiveStats:
    def __init__(self, total, gpu=False, enabled=True):
        self.total, self.gpu, self.enabled = total, gpu, enabled
        self.started = time.perf_counter()
        self.done = self.passes = self.kept = 0
        self.best = None
        self.pool = (0, 0)
        self.phase = 'running'
        self.recent_rate = 0.0
        self.last_update = self.started
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.ansi = terminal_ansi() if enabled else False
        self.drawn = False
        self.drawn_lines = 0
        self.thread = None

    def update(self, done, passes, kept, best, pool=(0, 0)):
        with self.lock:
            now = time.perf_counter()
            self.recent_rate = (done-self.done)/max(now-self.last_update, 1e-9)
            self.last_update = now
            self.done, self.passes, self.kept, self.best, self.pool = done, passes, kept, best, pool

    def start(self):
        if self.enabled:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        return self

    def _telemetry(self):
        if not self.gpu:
            return 'GPU: off'
        try:
            result = subprocess.run(['nvidia-smi', '--id=0',
                '--query-gpu=memory.used,memory.total,clocks.current.sm,utilization.gpu',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=1,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            memory, total, clock, utilization = result.stdout.strip().split(',')
            return 'GPU VRAM: {}/{} MiB | clock: {} MHz | util: {}%'.format(
                memory.strip(), total.strip(), clock.strip(), utilization.strip())
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return 'GPU telemetry: unavailable'

    def render(self, telemetry):
        with self.lock:
            elapsed = time.perf_counter()-self.started
            avg = self.done/max(elapsed, 1e-9)
            eta = (self.total-self.done)/avg if self.done else None
            ratio = self.done/self.total
            bar = '#'*int(20*ratio) + '-'*(20-int(20*ratio))
            ram = ram_mib()
            lines = [
                '[{}] {:6.2f}% {}/{} | passes: {} | kept: {} | {}'.format(
                    bar, 100*ratio, self.done, self.total, self.passes, self.kept, self.phase),
                '{} | elapsed {} | ETA {} | {:.1f} img/s avg | {:.1f} img/s batch'.format(
                    datetime.now().astimezone().strftime('%H:%M:%S'), duration(elapsed), duration(eta), avg, self.recent_rate),
                'RAM: {} MiB | pool: {:.0f}/{:.0f} MiB used/reserved | best: {} | {}'.format(
                    '{:.0f}'.format(ram) if ram is not None else 'N/A', *self.pool,
                    '{:.4f}'.format(self.best) if self.best is not None else '--', telemetry)]
        if self.ansi:
            width = max(20, shutil.get_terminal_size().columns-1)
            lines = [part for line in lines for part in textwrap.wrap(line, width=width)]
            prefix = '\x1b[{}A'.format(self.drawn_lines-1) if self.drawn_lines > 1 else ''
            sys.stdout.write(prefix + '\n'.join('\r\x1b[2K'+line for line in lines))
            sys.stdout.flush()
            self.drawn = True
            self.drawn_lines = len(lines)
        else:
            print(' | '.join(lines), flush=True)

    def _run(self):
        while not self.stop.is_set():
            self.render(self._telemetry())
            self.stop.wait(1 if self.ansi else 2)

    def close(self, phase):
        self.stop.set()
        if self.thread:
            self.thread.join()
        self.phase = phase
        if self.enabled:
            self.render(self._telemetry())
            if self.ansi:
                print()
