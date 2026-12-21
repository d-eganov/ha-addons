from __future__ import annotations

import pytest

from app.server import extract_channel


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("12345_CH1_2026-12-21_140000.jpeg", "CH1"),
        ("12345_ch2_2026-12-21_140000.jpeg", "CH2"),
        ("CH3.jpeg", "CH3"),
        ("event_CH10_snapshot.jpg", "CH10"),
        ("/share/smtp2mqtt/999_CH1_2026-12-21_140000.jpeg", "CH1"),
        ("no_channel_here.jpeg", None),
        ("CHANNEL1.jpeg", None),
        ("prefixCH1_suffix.jpeg", None),
    ],
)
def test_extract_channel(filename: str, expected: str | None) -> None:
    assert extract_channel(filename) == expected
