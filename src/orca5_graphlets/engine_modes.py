"""Instruction-set and backend modes, and the validated engine configuration."""

from dataclasses import dataclass
from enum import StrEnum

from orca5_graphlets.native_build import load_engine

TILE_BITS = (64, 128, 256)
RANGES = {"threads": (1, 64), "gallop_ratio": (1, 1024), "lpt_grain": (1, 4096)}


class IsaMode(StrEnum):
    """`auto` selects the widest supported set; every other mode is used exactly or refused."""

    AUTO = "auto"
    SCALAR = "scalar"
    AVX2 = "avx2"
    AVX512 = "avx512"
    NEON = "neon"


class BackendMode(StrEnum):
    CPU_SIMD = "cpu_simd"
    CPU_SCALAR = "cpu_scalar"
    CUDA_INT32 = "cuda_int32"


# Values of enum Isa in orca5_simd_engine.hpp.
ISA_CODES = {mode: code for code, mode in enumerate(IsaMode)}


class EngineConfigError(ValueError): ...


@dataclass(frozen=True, slots=True)
class EngineConfig:
    isa: IsaMode = IsaMode.AUTO
    backend: BackendMode = BackendMode.CPU_SIMD
    threads: int = 1
    gallop_ratio: int = 16  # gallop once one list is this many times longer than the other
    tile_bits: int = 256
    lpt_grain: int = 16  # vertices per scheduled group

    def __post_init__(self) -> None:
        for name, kind in (("isa", IsaMode), ("backend", BackendMode)):
            if not isinstance(getattr(self, name), kind):
                raise EngineConfigError(f"{name} must be a {kind.__name__}, got {getattr(self, name)!r}")
        for name, (low, high) in RANGES.items():
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise EngineConfigError(f"{name} must be an integer from {low} to {high}, got {value!r}")
        if type(self.tile_bits) is not int or self.tile_bits not in TILE_BITS:
            raise EngineConfigError(f"tile_bits must be one of {TILE_BITS}, got {self.tile_bits!r}")
        if self.backend is BackendMode.CPU_SCALAR and self.isa not in (IsaMode.AUTO, IsaMode.SCALAR):
            raise EngineConfigError(f"backend cpu_scalar cannot run isa {self.isa.value}")


def isas_in_mask(mask: int) -> tuple[IsaMode, ...]:
    return tuple(mode for mode, code in ISA_CODES.items() if mask >> code & 1)


def detect_supported_isas() -> tuple[IsaMode, ...]:
    """Instruction sets that are in the native library and that this CPU can execute."""
    return isas_in_mask(load_engine()[0].orca5_supported_isas())
