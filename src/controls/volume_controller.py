"""Interaction layer: thumb/index distance -> Windows master volume.

This module is intentionally isolated from gesture detection, following the
same pattern as click_controller.py. It does not read landmarks or compute
any new distance measurement. It consumes exactly one existing signal:

    LiveSignalProcessor.smoothed_ratio  (== measurements.hand_relative_pinch_ratio,
    EMA-smoothed) -- the SAME normalized thumb-index ratio already used to
    classify PINCH (<= PINCH_THRESHOLD) and OPEN (>= OPEN_THRESHOLD) in
    run_probe.py.

No new landmark-distance system is introduced.

Gesture / collision design
---------------------------
Volume is only active while the caller reports confirmed_gesture == "OPEN"
(passed in as `active`). Because PINCH requires ratio <= 0.45 and OPEN
requires ratio >= 0.65, these two ranges are already mutually exclusive by
construction of the existing (unmodified) thresholds -- there is a 0.20-wide
gap between them. As long as the user keeps the volume gesture within the
OPEN band, PINCH cannot also be confirmed on the same frames, so a real
mouse click cannot fire while volume is executing.

This module never calls, imports, or reads ClickController. There is no
code path from here to a click.

Mapping
-------
ratio_low (default 0.65, matches OPEN_THRESHOLD) -> 0% (low volume)
ratio_high (default 1.00, empirically-tunable upper bound for full
    thumb/index spread relative to hand size -- same "measure before
    freezing" convention already used for hand_relative_pinch_ratio itself)
Values are linearly interpolated between these and clamped to [0, 100].

Safety layering (mirrors click_controller.py)
----------------------------------------------
1. `enabled` is a master kill-switch.
2. `dry_run` (default True) computes the target volume and logs it but never
   calls the OS/adapter.
3. A percent-change deadzone (`min_change_percent`) is the primary mechanism
   preventing uncontrolled repeated volume commands: an executed command
   only fires when the target has moved enough from the last executed
   value. This reuses the already-smoothed input signal rather than adding
   a second smoothing layer.
4. The real OS call is delegated to a small adapter object so tests can
   inject a fake adapter instead of touching Windows audio, the same
   dependency-injection pattern ScrollController already uses for its
   optional `scroll_adapter`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol
import sys

try:
    from pycaw.pycaw import AudioUtilities

    HAS_PYCAW = True
except ImportError:
    HAS_PYCAW = False


class VolumeAdapter(Protocol):
    """Minimal interface the controller needs from a volume backend."""

    def set_volume(self, level: float) -> None:
        """Set absolute master volume. level is in [0.0, 1.0]."""
        ...


class PycawVolumeAdapter:
    """Windows Core Audio endpoint volume, via pycaw.

    Chosen because it is the standard, lightweight (not a large framework)
    way to set an ABSOLUTE system volume level from Python on Windows.
    The alternative already available in this project -- PyAutoGUI's
    'volumeup'/'volumedown' media-key presses -- only issues relative steps
    and cannot set or read an absolute target level, which would make the
    "bounded and predictable" mapping this task asks for unreliable (no way
    to know the starting point, so repeated key-presses would drift from
    the intended target over time).

    API note: pycaw 20251023 changed AudioUtilities.GetSpeakers() to return
    a higher-level AudioDevice wrapper rather than a raw COM pointer. The
    old Activate()/QueryInterface/cast dance no longer applies -- the
    wrapper exposes the endpoint volume interface directly via
    .EndpointVolume, which still implements the standard
    IAudioEndpointVolume methods used below (SetMasterVolumeLevelScalar).
    """

    def __init__(self) -> None:
        if not HAS_PYCAW:
            raise RuntimeError("pycaw not installed")
        device = AudioUtilities.GetSpeakers()
        self._endpoint = device.EndpointVolume

    def set_volume(self, level: float) -> None:
        self._endpoint.SetMasterVolumeLevelScalar(level, None)


@dataclass
class VolumeConfig:
    """Configuration for the volume interaction layer.

    ratio_low / ratio_high: usable thumb-index ratio range mapped to
        0%-100% volume. Defaults intentionally start at OPEN_THRESHOLD
        (0.65) so the volume gesture range never overlaps the PINCH range
        (<= 0.45) used for clicking.
    min_change_percent: deadzone. An executed volume command only fires
        when the computed target has moved at least this many percentage
        points from the last executed value. This is what prevents
        spamming identical/near-identical volume commands every frame.
    enabled: master switch, mirrors ClickConfig.enabled.
    dry_run: if True (default), the target volume is computed and returned
        but the adapter is never called.
    """

    ratio_low: float = 0.65
    ratio_high: float = 1.00
    min_change_percent: float = 2.0
    enabled: bool = True
    dry_run: bool = True


@dataclass
class VolumeResult:
    """Everything needed to log one frame's volume-layer decision."""

    active: bool  # was the caller-supplied gate (OPEN + not paused) open this frame
    target_percent: Optional[float]  # computed target volume, 0-100, clamped
    executed: bool  # the adapter was actually called this frame
    mode: str  # "disabled" / "dry-run" / "real-volume"
    suppressed_reason: Optional[str] = None


class VolumeController:
    """Maps the existing smoothed thumb-index ratio to Windows master volume."""

    def __init__(
        self,
        config: Optional[VolumeConfig] = None,
        adapter: Optional[VolumeAdapter] = None,
    ) -> None:
        self.config = config or VolumeConfig()
        self._adapter = adapter
        self._last_executed_percent: Optional[float] = None

        if (
            self.config.enabled
            and not self.config.dry_run
            and self._adapter is None
        ):
            if HAS_PYCAW:
                self._adapter = PycawVolumeAdapter()
            else:
                print(
                    "WARNING: pycaw not installed; volume_controller forced "
                    "into dry-run behavior for real-volume calls.",
                    file=sys.stderr,
                )

    def _mode_label(self) -> str:
        if not self.config.enabled:
            return "disabled"
        if self.config.dry_run:
            return "dry-run"
        return "real-volume"

    def _map_ratio_to_percent(self, ratio: float) -> float:
        """Linearly map ratio_low..ratio_high to 0..100, clamped."""
        lo, hi = self.config.ratio_low, self.config.ratio_high
        span = max(hi - lo, 1e-6)
        rel = (ratio - lo) / span
        rel = max(0.0, min(rel, 1.0))  # clamp to valid range
        return rel * 100.0

    def process(self, ratio: Optional[float], active: bool) -> VolumeResult:
        """Feed one frame's smoothed thumb-index ratio and gate; returns the decision.

        ratio: LiveSignalProcessor.smoothed_ratio for this frame (the exact
            existing pinch measurement). May be None if no hand is tracked.
        active: True only when the caller's confirmed_gesture == "OPEN" AND
            the (future) master interaction state is not PAUSED. Passing
            active=False is how Pause blocks volume execution -- there is
            no separate pause mechanism in this controller.
        """
        if not active or ratio is None:
            return VolumeResult(
                active=False,
                target_percent=None,
                executed=False,
                mode=self._mode_label(),
                suppressed_reason="inactive" if not active else "no ratio",
            )

        target_percent = self._map_ratio_to_percent(ratio)

        executed = False
        suppressed_reason: Optional[str] = None

        if not self.config.enabled:
            suppressed_reason = "volume layer disabled"
        else:
            changed_enough = (
                self._last_executed_percent is None
                or abs(target_percent - self._last_executed_percent)
                >= self.config.min_change_percent
            )

            if not changed_enough:
                suppressed_reason = "below change deadzone"
            elif self.config.dry_run:
                self._last_executed_percent = target_percent
                suppressed_reason = "dry-run mode"
            else:
                if self._adapter is None:
                    suppressed_reason = "no volume adapter available"
                else:
                    self._adapter.set_volume(target_percent / 100.0)
                    self._last_executed_percent = target_percent
                    executed = True

        return VolumeResult(
            active=True,
            target_percent=target_percent,
            executed=executed,
            mode=self._mode_label(),
            suppressed_reason=suppressed_reason,
        )

    def close(self) -> None:
        """No resources to release. Provided for interface symmetry with
        the other controllers."""
        return None


if __name__ == "__main__":
    controller = VolumeController(
        VolumeConfig(
            enabled=True,
            dry_run=True,  # Safe: does NOT touch real OS volume
        )
    )

    test_sequence = [
        (0.65, True),  # low end
        (0.65, True),  # repeat -- should be suppressed by deadzone
        (0.825, True),  # midpoint
        (1.00, True),  # high end
        (1.20, True),  # above range -- clamped to 100
        (0.50, True),  # below range -- clamped to 0
        (0.90, False),  # paused/not-OPEN -- must not execute
    ]

    print("VolumeController test")
    print("-" * 60)

    for ratio, active in test_sequence:
        result = controller.process(ratio, active)
        pct = f"{result.target_percent:.1f}" if result.target_percent is not None else "n/a"
        print(
            f"ratio={ratio:.3f} | active={str(active):5s} | "
            f"target%={pct:6s} | executed={str(result.executed):5s} | "
            f"mode={result.mode:10s} | reason={result.suppressed_reason}"
        )

    controller.close()
