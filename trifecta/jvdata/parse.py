"""固定長レコード群を NumPy の 2 次元 uint8 配列として一括展開・パースするモジュール。

Python ループで 1 行ずつスライスする代わりに、(行数, レコード長) の行列から列スライスで項目を切り出す。
数値項目は桁単位のベクトル演算で変換し、空白や `----` などの非数値は欠損（NaN）として扱う。
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .layout import Field, Layout

_D0, _D9, _SP = ord("0"), ord("9"), ord(" ")


def read_records(path: Path, types: Iterable[str]) -> dict[str, list[bytes]]:
    """生データファイルを 1 行ずつ読み込み、先頭 2 バイトのレコード種別ごとに分類して返す。"""
    want = {t.encode() for t in types}
    out: dict[str, list[bytes]] = {t: [] for t in types}
    with open(path, "rb", buffering=1 << 22) as f:
        for line in f:
            t = line[:2]
            if t in want:
                out[t.decode()].append(line.rstrip(b"\r\n"))
    return out


class Batch:
    """同一レコード種別の行をまとめたバッチ。"""

    def __init__(self, layout: Layout, lines: list[bytes]):
        self.layout = layout
        n, width = len(lines), layout.length
        # 規定長と異なる行数を記録し、右側を空白埋めまたは切り詰めて長さを揃える
        self.bad_length = sum(len(x) != width for x in lines)
        buf = b"".join(x.ljust(width)[:width] for x in lines)
        self.mat = np.frombuffer(buf, dtype=np.uint8).reshape(n, width) if n else np.zeros((0, width), np.uint8)

    def __len__(self) -> int:
        return self.mat.shape[0]

    def take(self, idx: np.ndarray) -> Batch:
        b = object.__new__(Batch)
        b.layout, b.bad_length, b.mat = self.layout, 0, self.mat[idx]
        return b

    def _field(self, name: str | Field) -> Field:
        return name if isinstance(name, Field) else self.layout[name]

    def _cols(self, f: Field, i: int | None) -> np.ndarray:
        """(n, length) の部分配列。i が None なら全要素を (n, count, length) で返す。"""
        offs = f.offsets()
        if i is not None:
            o = offs[i]
            return self.mat[:, o : o + f.length]
        idx = np.asarray(offs)[:, None] + np.arange(f.length)[None, :]
        return self.mat[:, idx]

    def raw(self, name: str | Field, i: int | None = 0) -> np.ndarray:
        """生バイト列のまま取得する（NumPy の固定長文字列 S 型）。"""
        f = self._field(name)
        a = np.ascontiguousarray(self._cols(f, i))
        return a.view(f"S{f.length}").reshape(a.shape[:-1])

    def str(self, name: str | Field, i: int | None = 0) -> np.ndarray:
        """ASCII 項目をデコードし、前後の空白を除去して返す。"""
        r = self.raw(name, i)
        return np.char.strip(np.char.decode(r, "ascii", errors="replace"))

    def text(self, name: str | Field, i: int | None = 0) -> list[str]:
        """全角文字を含む項目を cp932 でデコードし、前後の空白（全角含む）を除去して返す。"""
        r = self.raw(name, i)
        return [x.decode("cp932", errors="replace").strip() for x in r.tolist()]

    def num(self, name: str | Field, i: int | None = 0, scale: float = 1.0, signed: bool = False) -> np.ndarray:
        """数値項目を float64 配列へ変換する。数値として解釈できない値は NaN とする。

        右詰め数値の先頭空白は許容する。全空白、途中の空白、非数字記号を含む場合は NaN となる。
        signed=True を指定した場合、先頭 1 バイトの `+`、`-`、空白を符号として解釈する。
        """
        a = self._cols(self._field(name), i).astype(np.int16)
        sign = None
        if signed:
            head = a[..., 0]
            sign = np.where(head == ord("-"), -1.0, 1.0)
            ok_sign = (head == ord("-")) | (head == ord("+")) | (head == _SP)
            a = a[..., 1:]
        isdig = (a >= _D0) & (a <= _D9)
        isspace = a == _SP
        seen = np.cumsum(isdig, axis=-1) > 0
        valid = (isdig | (isspace & ~seen)).all(axis=-1) & isdig.any(axis=-1)
        if signed:
            valid &= ok_sign
        digits = np.where(isdig, a - _D0, 0).astype(np.int64)
        pw = 10 ** np.arange(a.shape[-1] - 1, -1, -1, dtype=np.int64)
        v = (digits * pw).sum(axis=-1).astype(np.float64)
        if sign is not None:
            v *= sign
        v = np.where(valid, v * scale, np.nan)
        return v
