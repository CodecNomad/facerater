from __future__ import annotations

import numpy as np


def synthetic_landmarks() -> np.ndarray:
    """A symmetric, neutral, 1000x1000 face built from documented landmark roles."""
    points = np.full((478, 3), 500.0 / 1000.0, dtype=np.float64)
    points[:, 2] = 0.0

    def put(index: int, x: float, y: float) -> None:
        points[index, 0] = x / 1000.0
        points[index, 1] = y / 1000.0

    def pair(right: int, left: int, x: float, y: float) -> None:
        put(right, x, y)
        put(left, 1000.0 - x, y)

    # Iris centers: IPD = 126 px; inner corners: 62 px apart.
    put(468, 437, 330)
    put(473, 563, 330)

    # Eyes: positive tilt (outer corners higher), opening 13 px, width ~46.27 px.
    pair(33, 263, 423, 330)
    pair(133, 362, 469, 335)
    pair(159, 386, 446, 324)
    pair(145, 374, 446, 337)

    # Brows: mean y = 309.6, sitting 22.9 px above the eye centers.
    pair(70, 300, 412, 308)
    pair(63, 293, 425, 309)
    pair(105, 334, 445, 310)
    pair(66, 296, 455, 310)
    pair(107, 336, 468, 311)

    # Cheeks, jaw, temples, midface, nose and mouth.
    pair(234, 454, 360, 400)
    pair(93, 323, 358, 430)
    pair(172, 397, 388, 575)
    pair(132, 361, 378, 535)
    pair(58, 288, 382, 470)
    pair(129, 358, 467.5, 420)
    pair(98, 327, 480, 415)
    pair(51, 281, 489, 320)  # nasal bridge proxy: 22 px wide
    pair(61, 291, 451, 505)
    put(127, 375, 230)
    put(356, 625, 230)

    # Midline: top, nasion, subnasale, lips, chin. Midface 155 px, lower face 165 px.
    put(10, 500, 240)
    put(168, 500, 300)
    put(2, 500, 455)
    put(0, 500, 470)
    put(8, 500, 285)
    put(152, 500, 620)
    put(13, 500, 480)
    put(14, 500, 490)
    put(17, 500, 500)
    return points
