"""Split extracted segments into overlapping, token-bounded chunks."""
import re
from typing import Callable

from engineering_assistant.schemas import Chunk, ExtractedDocument

CountFn = Callable[[list], list]   # list of strings -> list of token counts

_BULLET = re.compile(r"\s*(?:[\u2022\-\u2013*]|\d+[.)])\s")
SNAP_FLOOR = 0.7     # a chunk may end early at a sentence end, but not below 70% of the budget


class Chunker:
    def __init__(self, count_tokens: CountFn, max_tokens: int = 200,
                 overlap_tokens: int = 40, min_tokens: int = 10,
                 snap_to_sentences: bool = True):
        if max_tokens <= 0 or overlap_tokens < 0:
            raise ValueError("max_tokens must be > 0 and overlap_tokens >= 0")
        if overlap_tokens >= max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        self.count = count_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens
        self.snap = snap_to_sentences
        self.config = f"t{max_tokens}_o{overlap_tokens}" + ("_s" if snap_to_sentences else "")
        self.dropped = []          # (document, page, text) of junk pages we skipped

    # --- building blocks -------------------------------------------------
    def _split_long_line(self, line):
        """A line longer than the budget is split into word groups."""
        words = line.split()
        counts = self.count(words)
        pieces, cur, cur_n = [], [], 0
        for w, c in zip(words, counts):
            if cur and cur_n + c > self.max_tokens:
                pieces.append((" ".join(cur), cur_n))
                cur, cur_n = [], 0
            cur.append(w)
            cur_n += c
        if cur:
            pieces.append((" ".join(cur), cur_n))
        return pieces

    def _units(self, text):
        """Smallest pieces we pack: lines (blank lines kept as paragraph breaks)."""
        lines = text.split("\n")
        counts = self.count(lines)
        units = []
        for line, n in zip(lines, counts):
            if n <= self.max_tokens:
                units.append((line, n))
            else:
                units.extend(self._split_long_line(line))
        return units

    @staticmethod
    def _ends_sentence(text):
        t = text.rstrip()
        return (not t) or t[-1] in ".!?:;"

    def _starts_sentence(self, units, i):
        if i == 0 or self._ends_sentence(units[i - 1][0]):
            return True
        return bool(_BULLET.match(units[i][0]))

    def _snap_end(self, units, start, end, total):
        """Pull the chunk end back to the last sentence end, if that keeps >= 70% of the budget."""
        floor, t = SNAP_FLOOR * self.max_tokens, total
        for k in range(end - 1, start, -1):          # k = last unit kept
            if t < floor:
                break
            if self._ends_sentence(units[k][0]):
                return k + 1, t
            t -= units[k][1]
        return end, total

    def _snap_start(self, units, start, back, end):
        """Move the overlap start forward to the nearest sentence start."""
        for s in range(back, end):
            if s > start and self._starts_sentence(units, s):
                return s
        return back

    # --- main logic ------------------------------------------------------
    def chunk_text(self, text, drop_tiny=False):
        """Return [(chunk_text, token_count), ...] for one page/section."""
        units = self._units(text)
        n = len(units)
        out, start = [], 0
        while start < n:
            total, end = 0, start
            while end < n and (end == start or total + units[end][1] <= self.max_tokens):
                total += units[end][1]
                end += 1
            if self.snap and end < n:
                end, total = self._snap_end(units, start, end, total)
            body = "\n".join(u[0] for u in units[start:end]).strip()
            if body:
                out.append((body, total))
            if end >= n:
                break
            # overlap: step back over whole units until the overlap budget is used
            back, used = end, 0
            while back > start + 1 and used + units[back - 1][1] <= self.overlap_tokens:
                back -= 1
                used += units[back][1]
            if self.snap and back < end:
                back = self._snap_start(units, start, back, end)
            start = back            # always > old start, so the loop terminates
        # a page that is nothing but a few tokens ("Intentionally Left Blank", "Part II") is junk
        if drop_tiny and len(out) == 1 and out[0][1] < self.min_tokens:
            return []
        return out

    def chunk_document(self, doc: ExtractedDocument):
        chunks, idx = [], 0
        for seg in doc.segments:
            is_pdf_page = seg.page_number is not None
            pieces = self.chunk_text(seg.text, drop_tiny=is_pdf_page)
            if not pieces and seg.text.strip():
                self.dropped.append((doc.file_name, seg.page_number, seg.text.strip()))
            for body, n_tokens in pieces:
                chunks.append(Chunk(
                    chunk_id=f"{doc.document_id}_{self.config}_{idx:05d}",
                    document_id=doc.document_id,
                    document_name=doc.file_name,
                    page_number=seg.page_number,
                    page_label=seg.page_label,
                    section=seg.section,
                    text=body,
                    chunk_index=idx,
                    token_count=n_tokens,
                    chunking_config=self.config,
                ))
                idx += 1
        return chunks
