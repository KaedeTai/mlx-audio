"""Chinese G2P pipeline for MeloTTS, vendored from
myshell-ai/MeloTTS (melo/text/chinese.py @ commit 5b53847).

Produces phone / tone / word2ph aligned exactly with the PyTorch reference so
the BERT feature alignment used by MeloTTS continues to work unchanged.

Dependencies (install via pip): jieba, pypinyin, cn2an.
"""

from __future__ import annotations

import os
import re
from typing import List, Tuple

import cn2an
import jieba.posseg as psg
from pypinyin import Style, lazy_pinyin

from .tone_sandhi import ToneSandhi

# Match MeloTTS symbol set. The MLX text.py module uses "..." for the ellipsis
# but PyTorch MeloTTS uses the unicode "…". The PyTorch chinese.py module
# normalizes "..." -> "…" before tokenizing, so we keep the unicode form here
# in punctuation and the rep_map will be applied first.
_PUNCTUATION = ["!", "?", "…", ",", ".", "'", "-"]

_CURRENT_DIR = os.path.dirname(__file__)
_OPENCPOP_PATH = os.path.join(_CURRENT_DIR, "opencpop-strict.txt")

with open(_OPENCPOP_PATH, "r", encoding="utf-8") as f:
    pinyin_to_symbol_map = {
        line.split("\t")[0]: line.strip().split("\t")[1] for line in f.readlines()
    }


# Punctuation/character normalization map (1-to-1 with PT chinese.py).
rep_map = {
    "：": ",",
    "；": ",",
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "\n": ".",
    "·": ",",
    "、": ",",
    "...": "…",
    "$": ".",
    "“": "'",
    "”": "'",
    "‘": "'",
    "’": "'",
    "（": "'",
    "）": "'",
    "(": "'",
    ")": "'",
    "《": "'",
    "》": "'",
    "【": "'",
    "】": "'",
    "[": "'",
    "]": "'",
    "—": "-",
    "～": "-",
    "~": "-",
    "「": "'",
    "」": "'",
}


_tone_modifier = ToneSandhi()


def replace_punctuation(text: str) -> str:
    """Normalize punctuation and strip non-Chinese / non-allowed characters."""
    text = text.replace("嗯", "恩").replace("呣", "母")
    pattern = re.compile("|".join(re.escape(p) for p in rep_map.keys()))
    replaced_text = pattern.sub(lambda x: rep_map[x.group()], text)
    replaced_text = re.sub(
        r"[^一-龥" + "".join(_PUNCTUATION) + r"]+", "", replaced_text
    )
    return replaced_text


def text_normalize(text: str) -> str:
    """Convert digits to Chinese words and normalize punctuation."""
    numbers = re.findall(r"\d+(?:\.?\d+)?", text)
    for number in numbers:
        text = text.replace(number, cn2an.an2cn(number), 1)
    text = replace_punctuation(text)
    return text


def _get_initials_finals(word: str):
    initials: List[str] = []
    finals: List[str] = []
    orig_initials = lazy_pinyin(
        word, neutral_tone_with_five=True, style=Style.INITIALS
    )
    orig_finals = lazy_pinyin(
        word, neutral_tone_with_five=True, style=Style.FINALS_TONE3
    )
    for c, v in zip(orig_initials, orig_finals):
        initials.append(c)
        finals.append(v)
    return initials, finals


def _g2p(segments: List[str]):
    phones_list: List[str] = []
    tones_list: List[int] = []
    word2ph: List[int] = []
    for seg in segments:
        # MeloTTS strips ASCII letters from Chinese-only segments. Mixed
        # ZH+EN should be handled by chinese_mix.py (not vendored here).
        seg = re.sub("[a-zA-Z]+", "", seg)
        seg_cut = psg.lcut(seg)
        initials: List[List[str]] = []
        finals: List[List[str]] = []
        seg_cut = _tone_modifier.pre_merge_for_modify(seg_cut)
        for word, pos in seg_cut:
            if pos == "eng":
                # Should not happen because we stripped ASCII above.
                continue
            sub_initials, sub_finals = _get_initials_finals(word)
            sub_finals = _tone_modifier.modified_tone(word, pos, sub_finals)
            initials.append(sub_initials)
            finals.append(sub_finals)

        initials = sum(initials, [])
        finals = sum(finals, [])

        for c, v in zip(initials, finals):
            raw_pinyin = c + v
            # NOTE: post-process pypinyin outputs; we distinguish i, ii and iii.
            if c == v:
                assert c in _PUNCTUATION, (c, raw_pinyin)
                phone = [c]
                tone = "0"
                word2ph.append(1)
            else:
                v_without_tone = v[:-1]
                tone = v[-1]

                pinyin = c + v_without_tone
                assert tone in "12345", (tone, v, raw_pinyin)

                if c:
                    # Multi-syllable: rewrite the standard fusions.
                    v_rep_map = {
                        "uei": "ui",
                        "iou": "iu",
                        "uen": "un",
                    }
                    if v_without_tone in v_rep_map.keys():
                        pinyin = c + v_rep_map[v_without_tone]
                else:
                    # Single-syllable: expand y-/w-/yu- forms.
                    pinyin_rep_map = {
                        "ing": "ying",
                        "i": "yi",
                        "in": "yin",
                        "u": "wu",
                    }
                    if pinyin in pinyin_rep_map.keys():
                        pinyin = pinyin_rep_map[pinyin]
                    else:
                        single_rep_map = {
                            "v": "yu",
                            "e": "e",
                            "i": "y",
                            "u": "w",
                        }
                        if pinyin[0] in single_rep_map.keys():
                            pinyin = single_rep_map[pinyin[0]] + pinyin[1:]

                assert pinyin in pinyin_to_symbol_map.keys(), (
                    pinyin,
                    seg,
                    raw_pinyin,
                )
                phone = pinyin_to_symbol_map[pinyin].split(" ")
                word2ph.append(len(phone))

            phones_list += phone
            tones_list += [int(tone)] * len(phone)
    return phones_list, tones_list, word2ph


def g2p(text: str) -> Tuple[List[str], List[int], List[int]]:
    """Convert normalized Chinese text → (phones, tones, word2ph).

    Output is identical (sequence-for-sequence) to PT MeloTTS `chinese.g2p`.
    The caller is responsible for `text_normalize()` first.
    """
    pattern = r"(?<=[{0}])\s*".format("".join(_PUNCTUATION))
    sentences = [i for i in re.split(pattern, text) if i.strip() != ""]
    phones, tones, word2ph = _g2p(sentences)
    assert sum(word2ph) == len(phones), (sum(word2ph), len(phones), text)
    assert len(word2ph) == len(text), (len(word2ph), len(text), text)
    phones = ["_"] + phones + ["_"]
    tones = [0] + tones + [0]
    word2ph = [1] + word2ph + [1]
    return phones, tones, word2ph


__all__ = [
    "g2p",
    "text_normalize",
    "replace_punctuation",
    "pinyin_to_symbol_map",
]
