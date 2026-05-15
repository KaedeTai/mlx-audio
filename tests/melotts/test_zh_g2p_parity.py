"""Parity test: MLX zh_g2p vs PyTorch MeloTTS chinese.g2p.

Runs both implementations on a fixed set of Chinese sentences and asserts
exact equality of (phones, tones, word2ph) for pure-Chinese inputs.

Requires:
- MeloTTS PyTorch source available locally (set MELO_PT_TEXT to the path of
  the `melo/text` directory; default: ~/tts/mlx_explore/MeloTTS-pytorch/melo/text).
- jieba, pypinyin, cn2an installed in the same Python environment as MLX.

Usage:
    python tests/melotts/test_zh_g2p_parity.py
    MELO_PT_TEXT=/path/to/MeloTTS/melo/text python tests/melotts/test_zh_g2p_parity.py

Notes on the "mixed Chinese + ASCII" case:
    PT's replace_punctuation has a regex-range bug (`'-¿` reads as a range
    matching U+0027 through U+00BF, which includes ASCII letters). PT then
    asserts len(word2ph) == len(text) and crashes on inputs that contain
    embedded ASCII like "你好，這是 MeloTTS 中文測試。". The MLX path strips
    ASCII at normalize time and continues cleanly. This test treats the
    mixed-input divergence as an expected, documented difference.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

DEFAULT_PT_TEXT = (
    Path.home() / "tts" / "mlx_explore" / "MeloTTS-pytorch" / "melo" / "text"
)
PT_TEXT_DIR = Path(os.environ.get("MELO_PT_TEXT", DEFAULT_PT_TEXT))


def _load_pt_chinese() -> types.ModuleType:
    """Load PT MeloTTS chinese.py without installing the full melo package."""
    if not PT_TEXT_DIR.exists():
        raise SystemExit(
            f"PT MeloTTS source not found at {PT_TEXT_DIR}. "
            f"Set MELO_PT_TEXT to override."
        )
    pkg = types.ModuleType("pt_text_pkg")
    pkg.__path__ = [str(PT_TEXT_DIR)]
    sys.modules["pt_text_pkg"] = pkg

    def _load(name: str, rel: str):
        spec = importlib.util.spec_from_file_location(
            f"pt_text_pkg.{name}", PT_TEXT_DIR / rel
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"pt_text_pkg.{name}"] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("symbols", "symbols.py")
    _load("tone_sandhi", "tone_sandhi.py")
    return _load("chinese", "chinese.py")


def main() -> int:
    from mlx_audio.tts.models.melotts import zh_g2p as mlx_zh

    pt_zh = _load_pt_chinese()

    pure_zh = [
        "你好",
        "今天天氣很好",
        "我要去吃飯",
        "今天天氣很好，我們去吃飯吧。",
        "麻煩你拿一份報告給我，謝謝。",
        "我要去買飲料，等一下回來。",
        "下午三點半",
        "她說：「我們明天見。」",
        "1234 個人在排隊",
    ]
    mixed = ["你好，這是 MeloTTS 中文測試。"]

    all_ok = True
    print("--- pure Chinese parity ---")
    for raw in pure_zh:
        pt_norm = pt_zh.text_normalize(raw)
        mlx_norm = mlx_zh.text_normalize(raw)
        if pt_norm != mlx_norm:
            print(f"NORM MISMATCH on {raw!r}: PT={pt_norm!r} MLX={mlx_norm!r}")
            all_ok = False
            continue
        pt_p, pt_t, pt_w = pt_zh.g2p(pt_norm)
        mlx_p, mlx_t, mlx_w = mlx_zh.g2p(mlx_norm)
        if (pt_p, pt_t, pt_w) != (mlx_p, mlx_t, mlx_w):
            print(f"G2P MISMATCH on {raw!r}")
            print(f"  PT  phones: {pt_p}\n  MLX phones: {mlx_p}")
            print(f"  PT  tones : {pt_t}\n  MLX tones : {mlx_t}")
            print(f"  PT  w2ph  : {pt_w}\n  MLX w2ph  : {mlx_w}")
            all_ok = False
        else:
            print(f"OK  {raw!r}  -> {len(pt_p)} phones, sum(w2ph)={sum(pt_w)}")

    print("\n--- mixed (PT regex bug expected) ---")
    for raw in mixed:
        pt_norm = pt_zh.text_normalize(raw)
        mlx_norm = mlx_zh.text_normalize(raw)
        print(f"INPUT : {raw!r}")
        print(f"PT  norm: {pt_norm!r}")
        print(f"MLX norm: {mlx_norm!r}")
        try:
            pt_zh.g2p(pt_norm)
            print("PT  g2p : did not crash (unexpected)")
        except AssertionError:
            print("PT  g2p : AssertionError (expected)")
        try:
            mlx_p, _, _ = mlx_zh.g2p(mlx_norm)
            print(f"MLX g2p : {len(mlx_p)} phones (clean — ASCII stripped at normalize)")
        except Exception as e:  # pragma: no cover
            print(f"MLX g2p FAIL: {e!r}")
            all_ok = False

    if all_ok:
        print("\nALL PARITY TESTS PASSED")
        return 0
    print("\nFAILURES ABOVE")
    return 1


if __name__ == "__main__":
    sys.exit(main())
