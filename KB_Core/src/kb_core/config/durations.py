"""Durations as config writes them: `"20s"`, `"5m"`, `"1.5h"`, `"1d"`, or a bare number
of seconds.

One spelling, parsed in one place, so a `kb.toml`, an `EngineConfig` built in Python and
the text `show` prints all agree. Deliberately narrower than what a general date library
accepts: there is no `"5 minutes"`, no ISO 8601 and no compound form (`"1h30m"`), because a
config value that can be written five ways is read wrong in one of them."""
from __future__ import annotations

import math
import re
from datetime import timedelta

# Seconds per unit suffix, largest last so `format_duration` can walk it in reverse.
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}

# ASCII digits only: `\d` would also accept other scripts' digits, which float() happens to
# read but nobody means in a config file.
_DURATION = re.compile(r"([0-9]+(?:\.[0-9]+)?)([smhd])")

# The message never repeats what was given. A duration is not a secret, but the value that
# lands in the wrong field of a config file might be (a database URL pasted one line off).
_EXPECTED = ('expected a number of seconds or a number followed by s, m, h or d '
             '(for example "20s" or "5m")')

_MICROSECOND = timedelta(microseconds=1)


def parse_duration(value: object) -> timedelta:
    """`value` as a `timedelta`. An int or float is a number of seconds; a string is a
    number followed by `s`, `m`, `h` or `d`. Anything else, a negative or a non-finite
    amount raises `ValueError`.

    A bool is refused although it is an int: `every = true` is a mistake, not one second."""
    if isinstance(value, bool):
        raise ValueError(_EXPECTED)
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        match = _DURATION.fullmatch(value)
        if match is None:
            raise ValueError(_EXPECTED)
        seconds = float(match.group(1)) * _UNITS[match.group(2)]
    else:
        raise ValueError(_EXPECTED)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("a duration is a finite amount of time, zero or longer")
    try:
        return timedelta(seconds=seconds)
    except OverflowError:
        raise ValueError("a duration this long cannot be represented") from None


def format_duration(value: timedelta) -> str:
    """`value` in the spelling `parse_duration` reads, using the largest unit that divides
    it evenly: `"5m"`, `"20s"`, `"1d"`. A fraction of a second stays in seconds (`"0.5s"`),
    and zero is `"0s"`.

    Works on whole microseconds, never on a float, so the text round-trips exactly."""
    micros = value // _MICROSECOND
    if micros < 0:
        raise ValueError("a duration is zero or longer")
    seconds, fraction = divmod(micros, 1_000_000)
    if fraction:
        return f"{seconds}.{fraction:06d}".rstrip("0") + "s"
    for unit in ("d", "h", "m"):
        if seconds and seconds % _UNITS[unit] == 0:
            return f"{seconds // _UNITS[unit]}{unit}"
    return f"{seconds}s"
