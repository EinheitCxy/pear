"""Estimated sealed drink envelopes, including original and zero. SI units, bottom at z=0."""

from dataclasses import dataclass
from math import cos, isfinite, pi, sin

HEIGHT = 0.224
RADIUS = 0.031
MASS = 0.52
SIDES = 32
SKUS = ("cola", "zero")
# Olukayode et al., doi:10.5937/fme2601174o, Table 1. Dry static proxies
# for RetailMJCF, pending a pull test with the actual HEI pads and labels.
PET_PET_MU = 0.30
PAD_PET_MU = 0.49
# Normalized (height, radius) samples. Replace with measurements before hardware use.
PROFILE = (
    (0, 0.80),
    (0.018, 0.94),
    (0.055, 1),
    (0.15, 0.96),
    (0.28, 0.82),
    (0.34, 0.85),
    (0.40, 0.98),
    (0.43, 1),
    (0.66, 1),
    (0.72, 0.965),
    (0.76, 0.88),
    (0.82, 0.61),
    (0.86, 0.44),
    (0.89, 0.44),
    (0.895, 0.54),
    (0.905, 0.54),
    (0.91, 0.44),
    (0.925, 0.44),
    (0.93, 0.49),
    (0.99, 0.49),
    (1, 0.45),
)


SPRITE = (
    (0, 0.8),
    (0.02, 0.96),
    (0.06, 1),
    (0.19, 0.98),
    (0.29, 0.91),
    (0.38, 0.97),
    (0.41, 1),
    (0.65, 1),
    (0.71, 0.94),
    (0.80, 0.69),
    (0.87, 0.42),
    (0.90, 0.42),
    (0.92, 0.48),
    (0.99, 0.48),
    (1, 0.44),
)
FANTA = (
    (0, 0.8),
    (0.025, 0.96),
    (0.07, 1),
    (0.16, 0.96),
    (0.24, 0.88),
    (0.32, 0.97),
    (0.41, 0.92),
    (0.49, 1),
    (0.69, 1),
    (0.75, 0.95),
    (0.81, 0.78),
    (0.88, 0.43),
    (0.91, 0.43),
    (0.925, 0.47),
    (0.99, 0.47),
    (1, 0.42),
)
CAN = (
    (0, 0.82),
    (0.018, 0.84),
    (0.055, 1),
    (0.91, 1),
    (0.968, 0.85),
    (0.982, 0.85),
    (0.987, 0.89),
    (1, 0.89),
)
PET = ((0, 0.9), (0.05, 1), (0.72, 1), (0.8, 0.88), (0.89, 0.41), (0.92, 0.48), (1, 0.48))


@dataclass(frozen=True)
class Package:
    height: float
    radius: float
    mass: float
    profile: tuple[tuple[float, float], ...]
    friction: float | None = None
    pad_friction: float | None = None

    def __post_init__(self):
        for v in (self.height, self.radius, self.mass):
            if not isfinite(v) or v <= 0:
                raise ValueError("Expected positive, finite package dimensions and mass")
        for v in (self.friction, self.pad_friction):
            if v is not None and (not isfinite(v) or v <= 0):
                raise ValueError("Expected positive, finite contact friction")
        if (
            len(self.profile) < 2
            or self.profile[0][0] != 0
            or self.profile[-1][0] != 1
            or any(not a < b for (a, _), (b, _) in zip(self.profile, self.profile[1:]))
            or any(not 0 < r <= 1 for _, r in self.profile)
            or max(r for _, r in self.profile) != 1
        ):
            raise ValueError("Expected increasing normalized heights and positive normalized radii")

    def rings(self, section=None):
        for z, radius in self.profile if section is None else section:
            for i in range(SIDES):
                a = 2 * pi * i / SIDES
                yield (-self.radius * radius * cos(a), -self.radius * radius * sin(a), self.height * z)

    def convex_sections(self):
        """Split at every increase in slope so the hull cannot bridge a recess."""
        start = 0
        for i in range(1, len(self.profile) - 1):
            (za, ra), (zb, rb), (zc, rc) = self.profile[i - 1 : i + 2]
            if (rc - rb) * (zb - za) > (rb - ra) * (zc - zb):
                yield self.profile[start : i + 1]
                start = i
        yield self.profile[start:]

    def volume(self, section=None):
        section = self.profile if section is None else section
        return (
            pi
            * self.radius**2
            * self.height
            / 3
            * sum((b - a) * (r * r + r * s + s * s) for (a, r), (b, s) in zip(section, section[1:]))
        )


CANS = {
    "lager": Package(0.144, 0.031, 0.34, CAN),
    "beer": Package(0.144, 0.031, 0.34, CAN),
    "pinkcan": Package(0.15, 0.031, 0.34, CAN),
    "redcan": Package(0.12, 0.033, 0.345, CAN),
    "orange": Package(0.12, 0.033, 0.345, CAN),
    "qoo": Package(0.105, 0.027, 0.25, CAN),
    "can": Package(0.15, 0.031, 0.34, CAN),
}
PRODUCTS = {
    **dict.fromkeys(SKUS, Package(HEIGHT, RADIUS, MASS, PROFILE)),
    "sprite": Package(0.224, 0.032, 0.52, SPRITE),
    "fanta": Package(0.219, 0.033, 0.525, FANTA),
    "spring": Package(0.175, 0.028, 0.32, PET),
    "jug": Package(0.322, 0.054, 4.1, PET),
    "large": Package(0.302, 0.043, 1.55, PET),
    "green": Package(0.245, 0.031, 0.52, PET),
    "tea": Package(0.215, 0.031, 0.52, PET),
    **dict.fromkeys(
        ("juice", "water", "pink", "yellow", "brown", "soda", "dark", "coffee", "small"),
        Package(0.224, 0.031, 0.52, PET),
    ),
    **CANS,
}
