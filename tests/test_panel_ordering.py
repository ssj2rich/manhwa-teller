from __future__ import annotations

from private_manga_narrator.segmentation.panel_segmenter import sort_panels_reading_order


def test_sort_panels_ttb() -> None:
    bboxes = [
        (0, 100, 100, 200),
        (0, 0, 100, 50),
        (0, 60, 100, 90),
    ]
    out = sort_panels_reading_order(bboxes, "TTB")
    assert out == [
        (0, 0, 100, 50),
        (0, 60, 100, 90),
        (0, 100, 100, 200),
    ]


def test_sort_panels_ltr_rows() -> None:
    bboxes = [
        (200, 10, 300, 110),  # row1 right
        (10, 10, 110, 110),  # row1 left
        (200, 200, 300, 300),  # row2 right
        (10, 200, 110, 300),  # row2 left
    ]
    out = sort_panels_reading_order(bboxes, "LTR")
    assert out == [
        (10, 10, 110, 110),
        (200, 10, 300, 110),
        (10, 200, 110, 300),
        (200, 200, 300, 300),
    ]


def test_sort_panels_rtl_rows() -> None:
    bboxes = [
        (200, 10, 300, 110),
        (10, 10, 110, 110),
        (200, 200, 300, 300),
        (10, 200, 110, 300),
    ]
    out = sort_panels_reading_order(bboxes, "RTL")
    assert out == [
        (200, 10, 300, 110),
        (10, 10, 110, 110),
        (200, 200, 300, 300),
        (10, 200, 110, 300),
    ]

