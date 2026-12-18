"""Two-dimensional charging-time lookup for the supplied 350 kW-class maps.

Python 3.9+ standard library only. Temperature is average battery temperature;
SOC is BMS percent (50 means 50%, not 0.5). Source values are minutes.
Guide: Junhee Shin, Charging Time Lookup Table Guide, 2026-10-07, pp. 1-6.
This evaluates the supplied model tables; it does not validate their physics.
"""

import argparse
from bisect import bisect_right
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
from pathlib import Path
from types import MappingProxyType
import warnings

VERSION = "1.0.0"
TEMPERATURES_C = tuple(float(x) for x in range(-5, 26, 5))
SOC_AXIS_PCT = tuple(float(x) for x in range(0, 96, 5))


class DatasetError(ValueError):
    """CSV structure or values disagree with the documented map format."""


class LookupWarning(UserWarning):
    """A scalar lookup uses clipping or the reference-only full-charge map."""


def _finite(value, name):
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be a finite numeric scalar, not {value!r}.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite numeric scalar.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


@dataclass(frozen=True)
class ChargingTable:
    target_soc_pct: int
    values_min: tuple
    source_file: str
    sha256: str
    documented_blanks_filled: int

    @classmethod
    def from_csv(cls, path, target_soc_pct):
        if target_soc_pct not in (80, 100):
            raise ValueError("Only the supplied 80% and 100% target maps are supported.")
        path = Path(path)
        raw = path.read_bytes()
        try:
            rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
            if len(rows) != 8 or any(len(row) != 21 for row in rows):
                raise DatasetError("Expected one header and seven rows, each with 21 fields.")
            if rows[0][0] != "T_bat_C\\SOC_pct":
                raise DatasetError("Expected row temperature in Celsius and column SOC in percent.")
            if tuple(float(x) for x in rows[0][1:]) != SOC_AXIS_PCT:
                raise DatasetError("SOC columns must be ordered 0, 5, ..., 95 percent.")
            if tuple(float(row[0]) for row in rows[1:]) != TEMPERATURES_C:
                raise DatasetError("Temperature rows must be ordered -5, 0, ..., 25 Celsius.")
            values = []
            blanks = 0
            for row in rows[1:]:
                parsed = []
                for soc, cell in zip(SOC_AXIS_PCT, row[1:]):
                    if not cell.strip():
                        if target_soc_pct != 80 or soc < 80:
                            raise DatasetError(f"Undocumented missing cell: T={row[0]}, SOC={soc}.")
                        val = 0.0
                        blanks += 1
                    else:
                        val = float(cell)
                        if not math.isfinite(val) or val < 0:
                            raise DatasetError("All numeric charging times must be finite and nonnegative.")
                    if target_soc_pct == 80 and soc >= 80 and val != 0:
                        raise DatasetError("Charging to 80% from SOC >=80% must take zero minutes.")
                    parsed.append(val)
                values.append(tuple(parsed))
        except (ValueError, UnicodeError, csv.Error) as exc:
            raise DatasetError(f"{path.name}: {exc}") from exc
        return cls(target_soc_pct, tuple(values), path.name,
                   hashlib.sha256(raw).hexdigest(), blanks)


@dataclass(frozen=True)
class LookupResult:
    charging_time_min: float
    charging_time_s: float
    target_soc_pct: int
    input_temperature_c: float
    input_soc_pct: float
    used_temperature_c: float
    used_soc_pct: float
    temperature_clipped: bool
    soc_clipped: bool
    reference_only: bool
    notes: tuple
    source_file: str
    source_sha256: str


def _interval(axis, value):
    lo = max(0, min(bisect_right(axis, value) - 1, len(axis) - 2))
    return lo, (value - axis[lo]) / (axis[lo + 1] - axis[lo])


class ChargingLookup:
    """Load once; reuse for many queries. No arbitrary charger-power scaling."""

    def __init__(self, data_dir=None):
        root = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent
        self.tables = MappingProxyType({
            target: ChargingTable.from_csv(root / f"charging_time_to_{target}.csv", target)
            for target in (80, 100)
        })

    def evaluate(self, *, temperature_c, soc_pct, target_soc_pct=80, bounds="clip"):
        """Return time and provenance/diagnostics; never silently extrapolate.

        bounds='clip' follows the guide for finite physical SOC in [0,100].
        bounds='error' rejects values outside the table axes [-5,25] and [0,95].
        Physical SOC outside [0,100], nonfinite values, and unsupported targets
        always fail. No SOC fraction auto-detection is attempted.

        For target=100, SOC >95 (including 100) follows the guide's 95% clipping
        rule and yields a nonzero REFERENCE estimate. It is not a physically
        valid full-charge terminal condition. Use strict bounds to reject it.
        """
        t = _finite(temperature_c, "temperature_c")
        s = _finite(soc_pct, "soc_pct")
        target = _finite(target_soc_pct, "target_soc_pct")
        if target not in (80, 100):
            raise ValueError("Only target_soc_pct=80 or 100 is supported.")
        if not 0 <= s <= 100:
            raise ValueError("soc_pct must lie in [0,100]; supply percent, not a fraction.")
        if bounds not in ("clip", "error"):
            raise ValueError("bounds must be 'clip' or 'error'.")
        tc = min(max(t, TEMPERATURES_C[0]), TEMPERATURES_C[-1])
        sc = min(max(s, SOC_AXIS_PCT[0]), SOC_AXIS_PCT[-1])
        if bounds == "error" and (tc != t or sc != s):
            raise ValueError("Query outside tabulated temperature [-5,25] C or SOC [0,95] percent.")
        table = self.tables[int(target)]
        i, a = _interval(TEMPERATURES_C, tc)
        j, b = _interval(SOC_AXIS_PCT, sc)
        # Linear SOC interpolation in each temperature row, then temperature.
        low = (1 - b) * table.values_min[i][j] + b * table.values_min[i][j + 1]
        high = (1 - b) * table.values_min[i + 1][j] + b * table.values_min[i + 1][j + 1]
        minutes = (1 - a) * low + a * high
        notes = []
        if tc != t:
            notes.append("Battery temperature clipped to the map boundary; no temperature extrapolation.")
        if sc != s:
            notes.append("SOC above 95% clipped to the 95% column per the guide.")
        if target == 100:
            notes.append("Reference-only full-charge map: the region above 80% is model extrapolation.")
            if s > 95:
                notes.append("This clipped full-charge estimate is not a valid terminal condition at SOC=100%.")
        return LookupResult(minutes, minutes * 60, int(target), t, s, tc, sc,
                            tc != t, sc != s, target == 100, tuple(notes),
                            table.source_file, table.sha256)

    def evaluate_kelvin(self, *, temperature_k, soc_pct, target_soc_pct=80, bounds="clip"):
        k = _finite(temperature_k, "temperature_k")
        if k <= 0:
            raise ValueError("temperature_k must be positive Kelvin.")
        return self.evaluate(temperature_c=k - 273.15, soc_pct=soc_pct,
                             target_soc_pct=target_soc_pct, bounds=bounds)

    def charging_time_min(self, *, temperature_c, soc_pct, target_soc_pct=80, bounds="clip"):
        result = self.evaluate(temperature_c=temperature_c, soc_pct=soc_pct,
                               target_soc_pct=target_soc_pct, bounds=bounds)
        for note in result.notes:
            warnings.warn(note, LookupWarning, stacklevel=2)
        return result.charging_time_min

    def charging_time_s(self, *, temperature_k, soc_pct, target_soc_pct=80, bounds="clip"):
        """FMU interface: battery temperature in K, SOC in percent, result in s."""
        result = self.evaluate_kelvin(temperature_k=temperature_k, soc_pct=soc_pct,
                                      target_soc_pct=target_soc_pct, bounds=bounds)
        for note in result.notes:
            warnings.warn(note, LookupWarning, stacklevel=2)
        return result.charging_time_s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--temp-c", type=float)
    group.add_argument("--temp-k", type=float)
    p.add_argument("--soc-pct", type=float, required=True)
    p.add_argument("--target-soc", type=int, choices=(80, 100), default=80)
    p.add_argument("--bounds", choices=("clip", "error"), default="clip")
    p.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    try:
        lookup = ChargingLookup(args.data_dir)
        kwargs = dict(soc_pct=args.soc_pct, target_soc_pct=args.target_soc, bounds=args.bounds)
        result = (lookup.evaluate(temperature_c=args.temp_c, **kwargs) if args.temp_c is not None
                  else lookup.evaluate_kelvin(temperature_k=args.temp_k, **kwargs))
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(asdict(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
