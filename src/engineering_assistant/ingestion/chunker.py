"""Split extracted segments into overlapping, token-bounded chunks."""
from typing import Callable

from engineering_assistant.schemas import Chunk, ExtractedDocument

CountFn = Callable[[list], list]   # list of strings -> list of token counts


class Chunker:
    def __init__(self, count_tokens: CountFn, max_tokens: int = 200,
                 overlap_tokens: int = 40):
        if max_tokens <= 0 or overlap_tokens < 0:
            raise ValueError("max_tokens must be > 0 and overlap_tokens >= 0")
        if overlap_tokens >= max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        self.count = count_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.config = f"t{max_tokens}_o{overlap_tokens}"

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

    # --- main logic ------------------------------------------------------
    def chunk_text(self, text):
        """Return [(chunk_text, token_count), ...] for one page/section."""
        units = self._units(text)
        n = len(units)
        out, start = [], 0
        while start < n:
            total, end = 0, start
            while end < n and (end == start or total + units[end][1] <= self.max_tokens):
                total += units[end][1]
                end += 1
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
            start = back            # always > old start, so the loop terminates
        return out

    def chunk_document(self, doc: ExtractedDocument):
        chunks, idx = [], 0
        for seg in doc.segments:
            for body, n_tokens in self.chunk_text(seg.text):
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
