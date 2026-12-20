"""K-MUSIC 자동 음질 검사기 (CPU 전용).

    from kmusic_qc import check
    result = check("song.wav", separate_stems=True, reference="ref.mp3")
    result["overall"]  # "PASS" | "FAIL" | "REVIEW"
"""
__version__ = "0.2.0"

from .core import check, load_config  # noqa: E402,F401
