"""Region proposals and teacher corrections for ordered exam pages."""
from typing import Annotated

import cv2
import numpy as np
from pydantic import Field

from .capture import load_image
from .layout_detection import propose_layout
from .photo_layout import Box
from .providers import build_image_reader
from .schemas import Id, Layout, Model, Page, Question, Rect, Region
from .storage import read_model
from .telemetry import Audit

IDENTITY = "@identity"


class AnswerBox(Model):
    question_id: Id
    box: Box


class PageBoxes(Model):
    answers: Annotated[list[AnswerBox], Field(max_length=100)]
    identity: Box | None = None


def pixel_box(box, image):
    height, width = image.shape[:2]
    top, left, bottom, right = box
    x, end_x = round(left * width / 1000), round(right * width / 1000)
    y, end_y = round(top * height / 1000), round(bottom * height / 1000)
    return Rect(x=x, y=y, width=end_x-x, height=end_y-y)


def layout_from_pages(images, exam_id, question_ids, regions):
    pages = [Page(id=f"p{index + 1}", width=image.shape[1], height=image.shape[0])
             for index, image in enumerate(images)]
    answers = {qid: [] for qid in question_ids}
    identity = None
    for index, page in enumerate(pages):
        occupied = []
        for (page_index, qid), rect in regions.items():
            if page_index != index:
                continue
            if any(max(rect.x, other.x) < min(rect.x + rect.width, other.x + other.width)
                   and max(rect.y, other.y) < min(rect.y + rect.height, other.y + other.height)
                   for other in occupied):
                raise ValueError(f"{index + 1}. sayfada bölgeler çakışıyor.")
            occupied.append(rect)
            if qid == IDENTITY:
                if index != 0:
                    raise ValueError("Öğrenci bilgileri ilk sayfada olmalıdır.")
                identity = Region(id="student-info", page_id=page.id, rect=rect)
            else:
                base = f"a{question_ids.index(qid)+1}"
                region_id = f"{base}-{index+1}" if answers[qid] else base
                answers[qid].append(Region(id=region_id,
                                           page_id=page.id, rect=rect))
    for qid, rectangles in answers.items():
        if not rectangles:
            raise ValueError(f"{qid} için en az bir cevap alanı seçin.")
    return Layout(exam_id=exam_id, pages=pages,
                  questions=[Question(id=qid, prompts=[], answers=answers[qid]) for qid in question_ids],
                  identity_region=identity)


def prepare_regions(images, key, settings, runs, scratch, notify, review, always_review, *,
                    local_only=False, detection_images=None):
    ids = [question.question_id for question in key.questions]
    local = None
    reviewed_template = False
    for candidate in sorted(runs.glob("*/template/layout.json"), reverse=True):
        try:
            layout = read_model(candidate, Layout)
            if (layout.exam_id == key.exam_id and [q.id for q in layout.questions] == ids
                    and len(layout.pages) == len(images)
                    and all(np.array_equal(image, load_image(candidate.parent / f"blank-{i}.png"))
                            for i, image in enumerate(images))):
                local = layout
                reviewed_template = layout.schema_version == 2
                notify("log", "Sayfalarla eşleşen şablon bulundu")
                break
        except (OSError, ValueError, cv2.error):
            continue
    if local is None:
        proposal = propose_layout(detection_images if detection_images is not None else images, key.exam_id)
        local = proposal.layout
        for issue in getattr(proposal, "issues", ()):
            notify("log", f"OpenCV · {issue.page_id or 'Şablon'} · {issue.code}")
        if local and [q.id for q in local.questions] != ids:
            notify("log", "OpenCV · Bulunan sorular cevap anahtarıyla uyuşmuyor.")
            local = None
    if reviewed_template and not always_review:
        return local

    regions = {}
    if local:
        offsets = {page.id: i for i, page in enumerate(local.pages)}
        for question in local.questions:
            for region in question.answers:
                regions[offsets[region.page_id], question.id] = region.rect
        if local.identity_region:
            region = local.identity_region
            regions[offsets[region.page_id], IDENTITY] = region.rect

    provider = None if reviewed_template or local_only else build_image_reader(settings)
    if not local_only and not provider and not reviewed_template:
        notify("log", "Seçilen sağlayıcı boş form analizini desteklemiyor.")
    if provider:
        audit = Audit(scratch, settings, False, lambda message: notify("log", message))
        for index, image in enumerate(images):
            if index and local is not None:
                continue
            success, png = cv2.imencode(".png", image)
            if not success:
                continue
            proposal, _ = audit.invoke(
                index, f"Boş sayfa {index + 1}",
                lambda: provider.locate_page(png.tobytes(), ids, first_page=index == 0,
                                             timeout_seconds=settings.timeout_seconds),
                PageBoxes.model_validate_json,
            )
            if proposal is None:
                continue
            candidates = [(item.question_id, item.box) for item in proposal.answers if item.question_id in ids]
            if index == 0 and proposal.identity:
                candidates.append((IDENTITY, proposal.identity))
            for qid, box in candidates:
                try:
                    regions.setdefault((index, qid), pixel_box(box, image))
                except ValueError:
                    continue

    # A teacher confirms newly generated regions before personal data or answers are submitted.
    answers = sum(name != IDENTITY for _, name in regions)
    identity = "bulundu" if (0, IDENTITY) in regions else "bulunamadı"
    notify("log", f"{answers} cevap alanı önerildi · Kimlik kutusu {identity}.")
    return review(images, key.exam_id, ids, regions)
