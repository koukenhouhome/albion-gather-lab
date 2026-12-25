"""Key names Claude may use instead of scan codes (Issue #27, default of the decisions).

Scan code set 1, US layout. The input layer sends scan codes (ADR 0004), so a name is only a
spelling: `w` is the key in the W position whatever the keyboard layout prints on it.

Left out on purpose: Pause (the emergency stop key) and Num Lock, which shares its scan code
0x45; the input layer refuses that scan code in any case.
"""

from types import MappingProxyType
from typing import Final, Literal

from agl_contracts import Key

type KeyName = Literal[
    "esc",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "0",
    "minus",
    "equals",
    "backspace",
    "tab",
    "q",
    "w",
    "e",
    "r",
    "t",
    "y",
    "u",
    "i",
    "o",
    "p",
    "lbracket",
    "rbracket",
    "enter",
    "ctrl",
    "a",
    "s",
    "d",
    "f",
    "g",
    "h",
    "j",
    "k",
    "l",
    "semicolon",
    "quote",
    "backquote",
    "shift",
    "backslash",
    "z",
    "x",
    "c",
    "v",
    "b",
    "n",
    "m",
    "comma",
    "period",
    "slash",
    "rshift",
    "alt",
    "space",
    "capslock",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "f10",
    "f11",
    "f12",
    "rctrl",
    "ralt",
    "home",
    "up",
    "pageup",
    "left",
    "right",
    "end",
    "down",
    "pagedown",
    "insert",
    "delete",
]

_PLAIN: Final = {
    "esc": 0x01,
    **{str(n): 0x01 + n for n in range(1, 10)},
    "0": 0x0B,
    "minus": 0x0C,
    "equals": 0x0D,
    "backspace": 0x0E,
    "tab": 0x0F,
    **{name: 0x10 + i for i, name in enumerate("qwertyuiop")},
    "lbracket": 0x1A,
    "rbracket": 0x1B,
    "enter": 0x1C,
    "ctrl": 0x1D,
    **{name: 0x1E + i for i, name in enumerate("asdfghjkl")},
    "semicolon": 0x27,
    "quote": 0x28,
    "backquote": 0x29,
    "shift": 0x2A,
    "backslash": 0x2B,
    **{name: 0x2C + i for i, name in enumerate("zxcvbnm")},
    "comma": 0x33,
    "period": 0x34,
    "slash": 0x35,
    "rshift": 0x36,
    "alt": 0x38,
    "space": 0x39,
    "capslock": 0x3A,
    **{f"f{n}": 0x3A + n for n in range(1, 11)},
    "f11": 0x57,
    "f12": 0x58,
}
_EXTENDED: Final = {
    "rctrl": 0x1D,
    "ralt": 0x38,
    "home": 0x47,
    "up": 0x48,
    "pageup": 0x49,
    "left": 0x4B,
    "right": 0x4D,
    "end": 0x4F,
    "down": 0x50,
    "pagedown": 0x51,
    "insert": 0x52,
    "delete": 0x53,
}

KEYS: Final = MappingProxyType(
    {name: Key(scan_code=code) for name, code in _PLAIN.items()}
    | {name: Key(scan_code=code, extended=True) for name, code in _EXTENDED.items()}
)
"""Every `KeyName` and its key."""


_NAMES: Final = {key: name for name, key in KEYS.items()}


def name_of(key: Key) -> str:
    """The key's `KeyName`, or its scan code when it has none."""
    return _NAMES.get(key) or f"{'extended ' if key.extended else ''}{key.scan_code:#x}"


def key_named(name: KeyName) -> Key:
    return KEYS[name]
