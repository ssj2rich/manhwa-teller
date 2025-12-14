from __future__ import annotations

from pathlib import Path

from private_manga_narrator.utils.sorting import natural_sort_paths


def test_natural_sort_paths() -> None:
    names = [
        "page_1.png",
        "page_10.png",
        "page_2.png",
        "03.jpg",
        "2.jpg",
        "11.jpg",
        "ch12_p5.png",
        "ch12_p12.png",
        "page_001.png",
        "page_0002.png",
        "page_00010.png",
        "page_0003.png",
    ]
    paths = [Path(n) for n in names]
    out = [p.name for p in natural_sort_paths(paths)]
    assert out == [
        "2.jpg",
        "03.jpg",
        "11.jpg",
        "ch12_p5.png",
        "ch12_p12.png",
        "page_1.png",
        "page_001.png",
        "page_2.png",
        "page_0002.png",
        "page_0003.png",
        "page_10.png",
        "page_00010.png",
    ]

