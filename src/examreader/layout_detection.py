"""Propose a starting Layout from blank exam pages. No OCR, no provider calls.

The detector looks for two kinds of printed answer evidence, closed rectangular frames and
groups of regularly spaced horizontal rules, and pairs each with the printed text block
directly above it. Everything else is reported, not guessed: the result always lists every
candidate with a reason, and a Layout is attached only when no issue remains. A partially
understood exam never yields a (partial) Layout.

Assumptions: dark ink on light paper, upright and roughly axis-aligned blank scans, reading
order top to bottom, one answer area per question. Thresholds in DetectionSettings are
starting values checked on synthetic pages only; they are not measured success rates.

Integration example (no CLI changes needed; the file written is an ordinary Layout)::

    from pathlib import Path
    from examreader.capture import load_image, save_png
    from examreader.layout_detection import draw_review, propose_layout
    from examreader.storage import write_json

    pages = [Path("blank-1.png"), Path("blank-2.png")]
    images = [load_image(path) for path in pages]
    proposal = propose_layout(images, "fen-demo")
    write_json(Path("proposal.json"), proposal)          # candidates, matches, issues
    for index, page in enumerate(proposal.pages):         # overlays for the teacher
        save_png(Path(f"review-{index}.png"), draw_review(images[index], proposal, page.id))
    if proposal.layout is not None:                       # only when no issue remains
        write_json(Path("layout.json"), proposal.layout)  # teacher edits, then:
    # examreader template --layout layout.json --pages blank-1.png blank-2.png --out form
"""
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Literal, Self, Sequence

import cv2
import numpy as np
from pydantic import Field, TypeAdapter, model_validator

from .schemas import Document, Id, Layout, Model, Page, Question, Reason, Rect, Region, unique

__all__ = ["Candidate", "DetectionSettings", "Issue", "LayoutProposal", "Match",
           "draw_review", "propose_layout", "rect_iou"]


@dataclass(frozen=True)
class DetectionSettings:
    """Heuristic thresholds. Ratios are relative to page width (W) or page height (H)."""
    ink_contrast: int = 40           # gray levels below the paper level that count as ink
    blank_ink_fraction: float = 0.0005
    min_background: int = 150        # darker median means unsupported (inverted/dark) page
    min_rule_width: float = 0.25     # W: shortest rule or frame width
    min_frame_height: float = 0.05   # H: shortest frame or vertical edge
    bridge: float = 0.006            # W: gap bridged inside dotted or broken rules
    max_rule_thickness: float = 0.005  # H
    edge_coverage: float = 0.9       # share of a frame side that must be drawn
    answer_inset: float = 0.005      # W: margin kept between frame border and answer area
    max_frame_text: float = 0.015    # printed ink share allowed inside a frame
    page_border_area: float = 0.85   # frames covering more of the page are page borders
    min_rules: int = 3
    max_rule_gap: float = 0.08       # H: largest spacing between rules of one area
    max_spacing_variation: float = 0.25
    block_gap_w: float = 0.08        # W: horizontal merge distance of text into blocks
    block_gap_h: float = 0.02        # H: vertical merge distance of text into blocks
    min_block_ink: int = 30
    small_mark_w: float = 0.06       # W and H: blocks smaller than both are marks
    small_mark_h: float = 0.05
    max_prompt_gap: float = 0.10     # H: farthest a prompt may sit above its answer
    header_limit: float = 0.15       # H: text ending above this on a page is header text
    footer_start: float = 0.92       # H: text below this is footer text
    orphan_min_width: float = 0.25   # W: narrower trailing text is margin text
    prompt_padding: float = 0.006    # W

    def __post_init__(self):
        if self.min_rules < 2 or not 0 < self.edge_coverage <= 1:
            raise ValueError("Invalid detection settings")


# ---------------------------------------------------------------- public models

class Candidate(Model):
    id: Id
    page_id: Id
    kind: Literal["frame", "ruled_area", "text_block"]
    status: Literal["matched", "uncertain", "ignored"]
    rect: Rect
    reason: Reason
    measurements: dict[str, float] = Field(default_factory=dict)


class Match(Model):
    question_id: Id
    prompt_candidate_id: Id
    answer_candidate_id: Id
    prompt_gap: int = Field(ge=0)


class Issue(Model):
    code: Literal["blank_page", "dark_page", "no_answer_evidence", "incomplete_frame",
                  "divided_frame", "printed_text_in_frame", "answer_without_prompt",
                  "unattributed_text", "text_without_answer_area", "multi_column_suspected",
                  "overlapping_answers", "invalid_layout"]
    page_id: Id | None = None
    candidate_ids: list[Id] = Field(default_factory=list)
    message: Reason


class LayoutProposal(Document):
    """Reviewable detection result. `layout` is set if and only if `issues` is empty."""
    exam_id: Id
    pages: list[Page] = Field(min_length=1)
    candidates: list[Candidate]
    matches: list[Match]
    issues: list[Issue]
    layout: Layout | None = None

    @model_validator(mode="after")
    def check_proposal(self) -> Self:
        unique(c.id for c in self.candidates)
        known = {c.id for c in self.candidates}
        refs = [m.prompt_candidate_id for m in self.matches]
        refs += [m.answer_candidate_id for m in self.matches]
        refs += [i for issue in self.issues for i in issue.candidate_ids]
        if any(ref not in known for ref in refs):
            raise ValueError("Unknown candidate reference")
        if (self.layout is None) != bool(self.issues):
            raise ValueError("A layout is published only when no issue remains")
        if self.layout is not None and (self.layout.exam_id != self.exam_id
                                        or self.layout.pages != self.pages):
            raise ValueError("Layout differs from proposal")
        return self


def rect_iou(a: Rect, b: Rect) -> float:
    """Intersection over union of two half-open rectangles."""
    width = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    height = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
    inter = max(0, width) * max(0, height)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union


# ---------------------------------------------------------------- internal geometry

@dataclass(frozen=True)
class _Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return self.w * self.h

    def rect(self) -> Rect:
        return Rect(x=self.x0, y=self.y0, width=self.w, height=self.h)


def _contains(outer: _Box, inner: _Box) -> bool:
    return (outer.x0 <= inner.x0 and outer.y0 <= inner.y0
            and inner.x1 <= outer.x1 and inner.y1 <= outer.y1)


def _grow(box: _Box, margin: int) -> _Box:
    return _Box(box.x0 - margin, box.y0 - margin, box.x1 + margin, box.y1 + margin)


def _overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return min(a1, b1) - max(a0, b0)


@dataclass
class _Cand:
    kind: str
    box: _Box
    reason: str
    status: str = "ignored"
    measures: dict = field(default_factory=dict)
    tight: _Box | None = None     # unpadded ink box of a text block
    mark: bool = False            # small mark, never used for pairing
    id: str = ""


@dataclass
class _Answer:
    cand: _Cand
    ref_top: int                  # y of the first frame edge or ruled line
    outer_bottom: int


@dataclass
class _Issue:
    code: str
    cands: list
    message: str


@dataclass
class _Match:
    prompt: _Cand
    answer: _Cand
    gap: int


@dataclass
class _PageResult:
    cands: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    matches: list = field(default_factory=list)


# ---------------------------------------------------------------- image analysis

def _to_gray(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError("Expected a uint8 page image")
    if image.ndim == 3:
        if image.shape[2] not in (3, 4):
            raise ValueError("Expected a 3 or 4 channel page image")
        code = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        image = cv2.cvtColor(image, code)
    if min(image.shape) < 100:
        raise ValueError("Page image is too small")
    return image


def _kernel(width: int, height: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_RECT, (width, height))


def _edges(structure: np.ndarray, box: _Box, band: int) -> tuple[float, float, float, float]:
    return (float(structure[box.y0:box.y0 + band, box.x0:box.x1].any(axis=0).mean()),
            float(structure[box.y1 - band:box.y1, box.x0:box.x1].any(axis=0).mean()),
            float(structure[box.y0:box.y1, box.x0:box.x0 + band].any(axis=1).mean()),
            float(structure[box.y0:box.y1, box.x1 - band:box.x1].any(axis=1).mean()))


def _run(profile: np.ndarray, edge_band: int) -> int:
    """Measure to the inner edge of the first sustained border in the edge band."""
    start = next((i for i, value in enumerate(profile[:edge_band]) if value >= 0.6), 0)
    count = 0
    for value in profile[start:]:
        if value < 0.6:
            break
        count += 1
    return start + max(1, count)


def _borders(structure: np.ndarray, box: _Box, edge_band: int) -> tuple[int, int, int, int]:
    """Border thickness (top, bottom, left, right) measured along the middle of each side."""
    cap = max(2, min(max(12, edge_band + 4), box.h // 4, box.w // 4))
    xa, xb = box.x0 + box.w // 4, box.x1 - box.w // 4
    ya, yb = box.y0 + box.h // 4, box.y1 - box.h // 4
    return (_run(structure[box.y0:box.y0 + cap, xa:xb].mean(axis=1), edge_band),
            _run(structure[box.y1 - cap:box.y1, xa:xb].mean(axis=1)[::-1], edge_band),
            _run(structure[ya:yb, box.x0:box.x0 + cap].mean(axis=0), edge_band),
            _run(structure[ya:yb, box.x1 - cap:box.x1].mean(axis=0)[::-1], edge_band))


def _components(mask: np.ndarray):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return labels, [tuple(int(v) for v in stats[i][:4]) for i in range(1, count)]


def _group_rules(rules: list[tuple[_Box, int]], max_gap: int) -> list[list[tuple[_Box, int]]]:
    """Chain rules downward; rules at the same height start separate groups (columns)."""
    groups: list[list[tuple[_Box, int]]] = []
    for rule, yc in sorted(rules, key=lambda r: (r[1], r[0].x0)):
        best, best_overlap = None, 0.0
        for group in groups:
            if not 0 < yc - group[-1][1] <= max_gap:
                continue
            x0, x1 = min(r.x0 for r, _ in group), max(r.x1 for r, _ in group)
            share = _overlap(x0, x1, rule.x0, rule.x1) / min(x1 - x0, rule.w)
            if share >= 0.7 and share > best_overlap:
                best, best_overlap = group, share
        if best is None:
            groups.append([(rule, yc)])
        else:
            best.append((rule, yc))
    return groups


def _text_blocks(text_ink: np.ndarray, s: DetectionSettings) -> list[_Cand]:
    height, width = text_ink.shape
    merged = cv2.dilate(text_ink, _kernel(max(3, round(s.block_gap_w * width)),
                                          max(3, round(s.block_gap_h * height))))
    labels, boxes = _components(merged)
    pad = max(1, round(s.prompt_padding * width))
    blocks = []
    for index, (x, y, w, h) in enumerate(boxes, start=1):
        window = (labels[y:y + h, x:x + w] == index) & (text_ink[y:y + h, x:x + w] > 0)
        pixels = int(window.sum())
        if pixels < s.min_block_ink:
            continue
        rows, cols = np.flatnonzero(window.any(axis=1)), np.flatnonzero(window.any(axis=0))
        tight = _Box(x + int(cols[0]), y + int(rows[0]), x + int(cols[-1]) + 1, y + int(rows[-1]) + 1)
        padded = _Box(max(0, tight.x0 - pad), max(0, tight.y0 - pad),
                      min(width, tight.x1 + pad), min(height, tight.y1 + pad))
        cand = _Cand("text_block", padded, "Printed text block not used in the proposal.",
                     measures={"ink_pixels": float(pixels)}, tight=tight)
        cand.mark = tight.w < s.small_mark_w * width and tight.h < s.small_mark_h * height
        if cand.mark:
            cand.reason = "Small mark (registration mark, page number or stray ink); ignored."
        blocks.append(cand)
    return sorted(blocks, key=lambda c: (c.tight.y0, c.tight.x0))


def _analyze_page(gray: np.ndarray, page_id: str, page_index: int, s: DetectionSettings) -> _PageResult:
    height, width = gray.shape
    result = _PageResult()
    background = float(np.median(gray))
    if background < s.min_background:
        result.issues.append(_Issue("dark_page", [], "Page background is dark; only dark ink "
                                    "on light paper is supported."))
        return result
    ink = (gray < background - s.ink_contrast).astype(np.uint8)
    if float(ink.mean()) < s.blank_ink_fraction:
        result.issues.append(_Issue("blank_page", [], "Page has no printed content; declare it "
                                    "manually or drop it from the exam."))
        return result

    bridge = max(3, round(s.bridge * width))
    min_w = max(10, round(s.min_rule_width * width))
    min_h = max(10, round(s.min_frame_height * height))
    horizontal = cv2.morphologyEx(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, _kernel(bridge, 1)),
                                  cv2.MORPH_OPEN, _kernel(min_w, 1))
    vertical = cv2.morphologyEx(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, _kernel(1, bridge)),
                                cv2.MORPH_OPEN, _kernel(1, min_h))
    structure = cv2.bitwise_or(horizontal, vertical)
    text_ink = np.where(cv2.dilate(structure, _kernel(5, 5)) == 0, ink, 0).astype(np.uint8)

    answers: list[_Answer] = []
    frame_like: list[_Box] = []
    inset = max(1, round(s.answer_inset * width))
    _, boxes = _components(structure)
    for x, y, w, h in boxes:
        if w < min_w or h < min_h:
            continue
        outer = _Box(x, y, x + w, y + h)
        edge_band = max(4, round(0.008 * width))
        coverage = _edges(structure, outer, edge_band)
        sides = sum(value >= s.edge_coverage for value in coverage)
        if sides < 3:
            continue
        frame_like.append(outer)
        measures = {"edge_coverage_min": min(coverage)}
        if sides == 3:
            cand = _Cand("frame", outer, "Frame with a missing side; the answer area may continue "
                         "on another page or be cut off.", measures=measures)
            result.cands.append(cand)
            result.issues.append(_Issue("incomplete_frame", [cand], "Frame has only three drawn "
                                        "sides; its answer area is unclear."))
            continue
        if outer.area >= s.page_border_area * width * height:
            result.cands.append(_Cand("frame", outer, "Page border; not an answer area.",
                                      measures=measures))
            continue
        top, bottom, left, right = _borders(structure, outer, edge_band)
        inner = _Box(x + left + inset, y + top + inset, x + w - right - inset, y + h - bottom - inset)
        if inner.w < 8 or inner.h < 8:
            result.cands.append(_Cand("frame", outer, "Frame too small to hold an answer.",
                                      measures=measures))
            continue
        window = (slice(inner.y0, inner.y1), slice(inner.x0, inner.x1))
        text_fraction = float(text_ink[window].mean())
        measures.update(border_pixels=float(max(top, bottom, left, right)), text_fraction=text_fraction)
        cand = _Cand("frame", inner, "Closed rectangular frame; the answer area is the interior "
                     "inside the border.", measures=measures)
        result.cands.append(cand)
        answers.append(_Answer(cand, y, y + h))
        if (vertical[window].sum(axis=0) >= 0.6 * inner.h).any():
            result.issues.append(_Issue("divided_frame", [cand], "A vertical divider splits the "
                                        "frame; it may hold several answers or columns."))
        if text_fraction > s.max_frame_text:
            result.issues.append(_Issue("printed_text_in_frame", [cand], "Printed content inside "
                                        "the frame; it may contain the prompt."))

    # Horizontal rules that do not belong to a frame form ruled answer areas.
    max_thickness = max(3, round(s.max_rule_thickness * height))
    rules = []
    for x, y, w, h in _components(horizontal)[1]:
        box = _Box(x, y, x + w, y + h)
        if w < min_w or h > max_thickness or any(_contains(_grow(f, 3), box) for f in frame_like):
            continue
        rules.append((box, y + h // 2))
    for group in _group_rules(rules, max(4, round(s.max_rule_gap * height))):
        x0, x1 = min(r.x0 for r, _ in group), max(r.x1 for r, _ in group)
        first, last = group[0], group[-1]
        gaps = np.diff([yc for _, yc in group]).astype(float)
        if len(group) < s.min_rules:
            result.cands.append(_Cand("ruled_area", _Box(x0, first[0].y0, x1, last[0].y1),
                                      f"Only {len(group)} horizontal rule(s); too few to mark an "
                                      "answer area.", measures={"rules": float(len(group))}))
            continue
        variation = float(gaps.std() / gaps.mean())
        measures = {"rules": float(len(group)), "spacing_median": float(np.median(gaps)),
                    "spacing_variation": variation}
        if variation > s.max_spacing_variation:
            result.cands.append(_Cand("ruled_area", _Box(x0, first[0].y0, x1, last[0].y1),
                                      "Rules are spaced irregularly; not treated as an answer "
                                      "area.", measures=measures))
            continue
        top = max(0, first[1] - int(round(np.median(gaps))))
        cand = _Cand("ruled_area", _Box(x0, top, x1, last[0].y1), f"{len(group)} regularly spaced "
                     "horizontal rules; the area spans one line spacing above the first rule to "
                     "the last rule.", measures=measures)
        result.cands.append(cand)
        answers.append(_Answer(cand, first[0].y0, last[0].y1))

    blocks = _text_blocks(text_ink, s)
    result.cands.extend(blocks)
    for block in blocks:
        for answer in answers:
            region = _Box(answer.cand.box.x0, answer.ref_top, answer.cand.box.x1, answer.outer_bottom)
            if _contains(_grow(region, 2), block.tight):
                block.mark = True
                block.reason = "Printed text inside an answer area; not a prompt."

    if not answers:
        if not result.issues:
            result.issues.append(_Issue("no_answer_evidence", [c for c in result.cands
                                        if c.kind == "text_block" and not c.mark],
                                        "Printed content but no frame or group of ruled lines that "
                                        "marks an answer area."))
        return _finish(result)
    _pair(result, answers, blocks, page_index, width, height, s)
    return _finish(result)


def _pair(result: _PageResult, answers: list[_Answer], blocks: list[_Cand], page_index: int,
          width: int, height: int, s: DetectionSettings):
    answers = sorted(answers, key=lambda a: (a.ref_top, a.cand.box.x0))
    known = len(result.issues)
    for a, b in combinations(answers, 2):
        ba, bb = a.cand.box, b.cand.box
        across = _overlap(ba.x0, ba.x1, bb.x0, bb.x1)
        shared = _overlap(ba.y0, ba.y1, bb.y0, bb.y1)
        if across > 0 and shared > 0:
            result.issues.append(_Issue("overlapping_answers", [a.cand, b.cand],
                                        "Two answer candidates overlap."))
        elif shared > 0.5 * min(ba.h, bb.h):
            result.issues.append(_Issue("multi_column_suspected", [a.cand, b.cand],
                                        "Answer candidates sit side by side; reading order and "
                                        "question pairing are ambiguous."))
    if len(result.issues) > known:
        return
    usable = [c for c in blocks if not c.mark]
    max_gap = s.max_prompt_gap * height
    previous_bottom = 0
    for position, answer in enumerate(answers):
        band = [c for c in usable if c.tight.y0 >= previous_bottom and c.tight.y1 <= answer.ref_top]
        previous_bottom = answer.outer_bottom
        extras = list(band)
        if not band:
            result.issues.append(_Issue("answer_without_prompt", [answer.cand],
                                        _missing_prompt(page_index, position, None)))
            continue
        nearest = max(band, key=lambda c: (c.tight.y1, -c.tight.x0))
        gap = answer.ref_top - nearest.tight.y1
        mates = [c for c in band if c is not nearest and _overlap(
            c.tight.y0, c.tight.y1, nearest.tight.y0, nearest.tight.y1) >= 0.5 * min(c.tight.h, nearest.tight.h)]
        if mates:
            result.issues.append(_Issue("multi_column_suspected", [nearest, *mates],
                                        "Printed blocks sit side by side above an answer area; "
                                        "column order and pairing are ambiguous."))
            continue
        if position == 0 and nearest.tight.y1 <= s.header_limit * height:
            result.issues.append(_Issue("answer_without_prompt", [answer.cand],
                                        _missing_prompt(page_index, position, None, header=True)))
        elif gap > max_gap:
            result.issues.append(_Issue("answer_without_prompt", [answer.cand],
                                        _missing_prompt(page_index, position, gap)))
        else:
            extras.remove(nearest)
            limit = answer.ref_top
            nearest.box = replace(nearest.box, y1=min(nearest.box.y1, limit))
            if answer.cand.kind == "ruled_area":
                top = max(answer.cand.box.y0, nearest.tight.y1 + 1)
                answer.cand.box = replace(answer.cand.box, y0=top)
            nearest.status, answer.cand.status = "matched", "matched"
            nearest.reason = f"Printed block {gap} px above answer area; used as its prompt."
            result.matches.append(_Match(nearest, answer.cand, gap))
        stray = []
        for extra in extras:
            if position == 0 and extra.tight.y1 <= s.header_limit * height:
                extra.reason = "Page header text above the first question; ignored."
            else:
                stray.append(extra)
        if stray:
            result.issues.append(_Issue("unattributed_text", stray, "Printed text between answer "
                                        "areas is not the nearest block above the answer; it may "
                                        "be part of the prompt or a question without answer area."))
    orphans = []
    for block in usable:
        if block.tight.y0 >= previous_bottom:
            if block.tight.y1 > s.footer_start * height or block.tight.w < s.orphan_min_width * width:
                block.reason = "Footer or margin text below the last answer area; ignored."
            else:
                orphans.append(block)
    if orphans:
        result.issues.append(_Issue("text_without_answer_area", orphans, "Printed text below the "
                                    "last answer area has no answer area of its own."))


def _missing_prompt(page_index: int, position: int, gap: int | None, header: bool = False) -> str:
    if header:
        text = "Only text in the page header zone precedes the answer area; it may be a title " \
               "rather than a prompt."
    elif gap is None:
        text = "No printed block close enough above the answer area."
    else:
        text = f"Nearest printed block is {gap} px above the answer area, beyond the allowed distance."
    if page_index > 0 and position == 0:
        text += " It may continue a question from the previous page; multi-page questions must " \
                "be declared manually."
    return text


def _finish(result: _PageResult) -> _PageResult:
    for issue in result.issues:
        for cand in issue.cands:
            if cand.status != "uncertain":
                cand.status = "uncertain"
                cand.reason = f"{issue.code}: {issue.message}"
    return result


# ---------------------------------------------------------------- public entry points

def propose_layout(images: Sequence[np.ndarray], exam_id: str,
                   settings: DetectionSettings | None = None) -> LayoutProposal:
    """Analyze blank page images (in page order) and return a reviewable proposal.

    Ids are derived from reading order only (pages p1.., questions q1.., answers a1.., prompts
    q1-prompt..), so identical input and settings always give identical ids. The returned
    Layout, when present, is a proposal that a teacher should still review.
    """
    settings = settings or DetectionSettings()
    exam_id = TypeAdapter(Id).validate_python(exam_id)
    if len(images) == 0:
        raise ValueError("At least one page image is required")
    pages, candidates, matches, issues, questions = [], [], [], [], []
    for index, image in enumerate(images):
        gray = _to_gray(image)
        page_id = f"p{index + 1}"
        pages.append(Page(id=page_id, width=int(gray.shape[1]), height=int(gray.shape[0])))
        result = _analyze_page(gray, page_id, index, settings)
        counters: dict[str, int] = {}
        for cand in sorted(result.cands, key=lambda c: (c.box.y0, c.box.x0)):
            counters[cand.kind] = counters.get(cand.kind, 0) + 1
            cand.id = f"{page_id}-{cand.kind[0]}{counters[cand.kind]}"
            candidates.append(Candidate(id=cand.id, page_id=page_id, kind=cand.kind,
                                        status=cand.status, rect=cand.box.rect(), reason=cand.reason,
                                        measurements={k: float(v) for k, v in cand.measures.items()}))
        for found in sorted(result.matches, key=lambda m: (m.answer.box.y0, m.answer.box.x0)):
            number = len(matches) + 1
            matches.append(Match(question_id=f"q{number}", prompt_candidate_id=found.prompt.id,
                                 answer_candidate_id=found.answer.id, prompt_gap=found.gap))
            questions.append(Question(
                id=f"q{number}",
                prompts=[Region(id=f"q{number}-prompt", page_id=page_id, rect=found.prompt.box.rect())],
                answers=[Region(id=f"a{number}", page_id=page_id, rect=found.answer.box.rect())]))
        issues.extend(Issue(code=i.code, page_id=page_id, candidate_ids=[c.id for c in i.cands],
                            message=i.message) for i in result.issues)
    layout = None
    if not issues:
        try:
            layout = Layout(exam_id=exam_id, pages=pages, questions=questions)
        except ValueError as error:
            issues.append(Issue(code="invalid_layout", message=str(error)[:300] or "Invalid layout"))
    return LayoutProposal(exam_id=exam_id, pages=pages, candidates=candidates, matches=matches,
                          issues=issues, layout=layout)


_COLORS = {"matched": (0, 130, 0), "uncertain": (0, 140, 255), "ignored": (160, 160, 160)}


def draw_review(image: np.ndarray, proposal: LayoutProposal, page_id: str) -> np.ndarray:
    """Overlay candidates (green matched, orange uncertain, gray ignored) and issue codes."""
    if page_id not in {p.id for p in proposal.pages}:
        raise ValueError("Unknown page")
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for cand in proposal.candidates:
        if cand.page_id != page_id:
            continue
        r, color = cand.rect, _COLORS[cand.status]
        cv2.rectangle(canvas, (r.x, r.y), (r.x + r.width - 1, r.y + r.height - 1), color, 2)
        cv2.putText(canvas, f"{cand.id} {cand.status}", (r.x + 3, r.y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    row = 20
    for issue in proposal.issues:
        if issue.page_id in (None, page_id):
            cv2.putText(canvas, f"ISSUE {issue.code}", (10, row), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 220), 2, cv2.LINE_AA)
            row += 22
    return canvas
