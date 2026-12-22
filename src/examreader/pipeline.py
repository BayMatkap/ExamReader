"""File orchestration. All image references in run manifests are relative to the run root."""
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

import cv2
import numpy as np

from .capture import encode_png, load_image, save_png
from .config import Settings
from .grading import grade_question
from .identity import identify_paper
from .page_alignment import align_photo, regions_on
from .preprocessing import visible_polygon
from .providers import build_grader, build_recognizer
from .providers.base import ImageInput
from .recognition import recognize_question
from .schemas import (AlignedPage, Alignment, AnswerKey, Crops, Layout, Readings, Report,
                      Segments, Source, unique)
from .segmentation import crop_region, fully_visible, preview
from .storage import artifact, digest, read_model, stage_dir, write_json
from .telemetry import Audit


@contextmanager
def timed_stage(path, name):
    started = time.perf_counter()
    with stage_dir(path) as out:
        yield out
        write_json(out / "stage.json", {"stage": name, "elapsed_seconds": time.perf_counter()-started})


def create_template(layout_path: Path, blanks: list[Path], output: Path):
    layout = read_model(layout_path, Layout)
    with timed_stage(output, "template") as out:
        for index, (page, path) in enumerate(zip(layout.pages, blanks, strict=True)):
            image = load_image(path)
            if image.shape[:2] != (page.height, page.width):
                raise ValueError("Blank dimensions differ from layout")
            save_png(out / f"blank-{index}.png", image)
            save_png(out / f"preview-{index}.png", preview(layout, page.id, image))
        write_json(out / "layout.json", layout)


def align(template: Path, students: list[Path], root: Path, *, run_id: UUID | None = None,
          registrations=None):
    layout = read_model(template / "layout.json", Layout)
    with timed_stage(root, "align") as out:
        frozen = out / "template"
        frozen.mkdir()
        write_json(frozen / "layout.json", layout)
        pages = []
        for index, (page, path) in enumerate(zip(layout.pages, students, strict=True)):
            blank_name = f"blank-{index}.png"
            shutil.copyfile(template / blank_name, frozen / blank_name)
            blank = load_image(frozen / blank_name)
            if blank.shape[:2] != (page.height, page.width):
                raise ValueError("Template image dimensions differ from layout")
            original = f"original-{index}{path.suffix.lower()}"
            shutil.copyfile(path, out / original)
            student = load_image(out / original)
            height, width = student.shape[:2]
            result = (registrations[index] if registrations is not None
                      else align_photo(student, blank, regions_on(layout, index)))
            image = result.image
            if image is None and result.matrix is not None:
                image = cv2.warpPerspective(student, np.asarray(result.matrix), (page.width, page.height),
                                            borderValue=(255, 255, 255))
            aligned_name = None
            if image is not None:
                aligned_name = f"aligned-{index}.png"
                save_png(out / aligned_name, image)
            pages.append(AlignedPage(page_id=page.id, original=original, aligned=aligned_name,
                                     original_width=width, original_height=height,
                                     matrix=result.matrix, diagnostics=result.diagnostics, error=result.error))
        write_json(out / "alignment.json", Alignment(run_id=run_id or uuid4(), exam_id=layout.exam_id, pages=pages))


def segment(root: Path):
    alignment = read_model(root / "alignment.json", Alignment)
    layout = read_model(root / "template/layout.json", Layout)
    if (layout.exam_id != alignment.exam_id or
            [p.id for p in layout.pages] != [p.page_id for p in alignment.pages]):
        raise ValueError("Alignment and template mismatch")
    pages = {p.page_id: p for p in alignment.pages}
    with timed_stage(root / "segments", "segment") as out:
        images = {p.page_id: load_image(artifact(root, p.aligned)) for p in pages.values() if p.aligned}
        footprints = {p.page_id: visible_polygon(p.matrix, p.original_width, p.original_height)
                      for p in pages.values() if p.matrix is not None}
        questions = []
        for index, question in enumerate(layout.questions):
            sources = []
            error = None
            for position, region in enumerate(question.answers):
                page = pages[region.page_id]
                if page.error or region.page_id not in images:
                    error = page.error or "missing_aligned_page"
                    continue
                if not fully_visible(region.rect, footprints[region.page_id]):
                    error = "incomplete_answer_region"
                    continue
                filename = f"crop-{index}-{position}.png"
                save_png(out / filename, crop_region(images[region.page_id], region.rect))
                sources.append(Source(**region.model_dump(), image=f"segments/{filename}",
                                      sha256=digest(out / filename)))
            questions.append(Crops(question_id=question.id, sources=sources, error=error))
        write_json(out / "segments.json", Segments(run_id=alignment.run_id, exam_id=layout.exam_id,
                                                   questions=questions))


def check_paper(root, paper):
    alignment = read_model(root / "alignment.json", Alignment)
    layout = read_model(root / "template/layout.json", Layout)
    if (paper.run_id, paper.exam_id) != (alignment.run_id, alignment.exam_id):
        raise ValueError("Artifact belongs to another paper")
    if [q.question_id for q in paper.questions] != [q.id for q in layout.questions]:
        raise ValueError("Question list differs from template")
    for item, question in zip(paper.questions, layout.questions, strict=True):
        expected = {r.id: r for r in question.answers}
        unique(source.id for source in item.sources)
        for source in item.sources:
            region = expected.get(source.id)
            if region is None or source.page_id != region.page_id or source.rect != region.rect:
                raise ValueError("Source differs from template region")
        if not item.error and [s.id for s in item.sources] != list(expected):
            raise ValueError("Missing or reordered source images")
    return layout


def recognize(root: Path, settings: Settings, *, progress=None):
    segments = read_model(root / "segments/segments.json", Segments)
    layout = check_paper(root, segments)
    provider = build_recognizer(settings.recognition)
    prompt_page_ids = {region.page_id for question, crops in zip(layout.questions, segments.questions)
                       if not crops.error for region in question.prompts}
    blank_pages = {page.id: load_image(artifact(root, f"template/blank-{index}.png"))
                   for index, page in enumerate(layout.pages) if page.id in prompt_page_ids}
    with timed_stage(root / "recognition", "recognize") as out:
        audit = Audit(out, settings.recognition, settings.save_raw, progress)
        questions = []
        for index, (question, crops) in enumerate(zip(layout.questions, segments.questions, strict=True)):
            prompts = () if crops.error else tuple(
                ImageInput(region.id, encode_png(crop_region(blank_pages[region.page_id], region.rect)))
                for region in question.prompts
            )
            questions.append(recognize_question(root, index, crops, provider, audit, prompt_images=prompts))
        write_json(out / "readings.json", Readings(run_id=segments.run_id, exam_id=segments.exam_id,
                   provider=settings.recognition.provider, model=settings.recognition.model, questions=questions))


def grade(root: Path, key_path: Path, settings: Settings, output: Path | None = None, *, progress=None):
    readings_file = "recognition/readings.json"
    readings = read_model(root / readings_file, Readings)
    check_paper(root, readings)
    key = read_model(key_path, AnswerKey)
    rubrics = {q.question_id: q for q in key.questions}
    if key.exam_id != readings.exam_id or set(rubrics) != {q.question_id for q in readings.questions}:
        raise ValueError("Answer key does not match paper")
    provider = build_grader(settings.grading)
    destination = output or root / "grading"
    # Alternate grading directories stay beside the other stages so links remain portable.
    if destination.resolve().parent != root.resolve():
        raise ValueError("Grade output must be a new direct child of the run")
    with timed_stage(destination, "grade") as out:
        audit = Audit(out, settings.grading, settings.save_raw, progress)
        grades = [grade_question(i, q, rubrics[q.question_id], provider, audit)
                  for i, q in enumerate(readings.questions)]
        pending = sum(g.status == "needs_review" for g in grades)
        write_json(out / "answer-key.json", key)
        report = Report(run_id=readings.run_id, exam_id=key.exam_id, provider=settings.grading.provider,
                        model=settings.grading.model, readings_file=readings_file, questions=grades,
                        maximum=sum(g.maximum for g in grades), pending=pending,
                        total=None if pending else sum(g.score for g in grades))
        write_json(out / "result.json", report)
    return report


def run(template: Path, students: list[Path], key: Path, settings: Settings, root: Path):
    align(template, students, root)
    layout = read_model(root / "template/layout.json", Layout)
    if layout.identity_region:
        identify_paper(root, layout, settings.recognition)
    segment(root)
    recognize(root, settings)
    return grade(root, key, settings)
