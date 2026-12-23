"""Modular image representation (lib/jxl/modular/modular_image.h).

A modular image is a list of integer *channels*. Some leading channels can
be *meta channels* (for example a palette) that are not pixels of the final
image. Transforms (RCT, Palette, Squeeze) change the channel list when
applied and restore it when undone.
"""

from __future__ import annotations


class Channel:
    """One plane of integer samples stored as a list of rows.

    ``hshift``/``vshift`` record how much the channel is subsampled
    relative to the frame (-1 marks meta channels such as a palette).
    """

    __slots__ = ("w", "h", "hshift", "vshift", "rows")

    def __init__(self, w: int, h: int, hshift: int = 0, vshift: int = 0, rows=None):
        self.w = w
        self.h = h
        self.hshift = hshift
        self.vshift = vshift
        self.rows = rows if rows is not None else [[0] * w for _ in range(h)]

    def same_shape(self, other: "Channel") -> bool:
        return (self.w == other.w and self.h == other.h
                and self.hshift == other.hshift and self.vshift == other.vshift)

    def copy(self) -> "Channel":
        return Channel(self.w, self.h, self.hshift, self.vshift, [r[:] for r in self.rows])

    def __repr__(self) -> str:
        return f"Channel({self.w}x{self.h}, shift=({self.hshift},{self.vshift}))"


class ModularImage:
    """A list of channels plus the transforms that produced them."""

    def __init__(self, w: int, h: int, bitdepth: int, nb_channels: int):
        self.w = w
        self.h = h
        self.bitdepth = bitdepth
        self.channels = [Channel(w, h) for _ in range(nb_channels)]
        self.nb_meta_channels = 0
        self.transforms: list = []

    def undo_transforms(self, wp_header) -> None:
        """Undo every transform, last one first (Image::undo_transforms)."""
        while self.transforms:
            t = self.transforms.pop()
            t.inverse(self, wp_header)

    def __repr__(self) -> str:
        return f"ModularImage({self.w}x{self.h}, meta={self.nb_meta_channels}, {self.channels})"
