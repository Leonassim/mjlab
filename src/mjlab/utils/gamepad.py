"""Gamepad sticks read in the background (needs the `inputs` package)."""

import fcntl
import struct
import threading

import inputs

_AXES = {"ABS_X": 0, "ABS_Y": 1, "ABS_Z": 2, "ABS_RX": 3, "ABS_RY": 4, "ABS_RZ": 5}
_DEFAULT_RANGE = (-32768, 32767)


def _axis_ranges(path: str) -> dict[str, tuple[int, int]]:
  """Range of each axis from the driver, without the axes the pad does not have."""
  ranges = {}
  with open(path, "rb") as device:
    for name, code in _AXES.items():
      request = (2 << 30) | (24 << 16) | (ord("E") << 8) | (0x40 + code)  # EVIOCGABS
      try:
        info = fcntl.ioctl(device, request, bytes(24))
      except OSError:
        continue
      _, low, high, *_ = struct.unpack("6i", info)
      if high > low:
        ranges[name] = (low, high)
  return ranges


class Gamepad:
  """Sticks in [-1, 1], positive forward and to the left, with a dead zone."""

  def __init__(self, dead_zone: float = 0.1):
    pads = inputs.devices.gamepads
    if not pads:
      raise RuntimeError("no gamepad found")
    self.dead_zone = dead_zone
    self.ranges = _axis_ranges(pads[0].get_char_device_path())
    # On an Xbox pad ABS_Z is a trigger, on a DualShock it is the right stick.
    self.right_x = "ABS_RX" if "ABS_RX" in self.ranges else "ABS_Z"
    self.axes = {"ABS_X": 0.0, "ABS_Y": 0.0, self.right_x: 0.0}
    threading.Thread(target=self._read, daemon=True).start()

  def _read(self) -> None:
    while True:
      for event in inputs.get_gamepad():
        if event.code in self.axes:
          low, high = self.ranges.get(event.code, _DEFAULT_RANGE)
          value = 1.0 - 2.0 * (event.state - low) / (high - low)
          self.axes[event.code] = value if abs(value) >= self.dead_zone else 0.0

  @property
  def sticks(self) -> tuple[float, float, float]:
    """(left stick forward, left stick left, right stick left)."""
    return self.axes["ABS_Y"], self.axes["ABS_X"], self.axes[self.right_x]
