"""New paper form and background execution for the desktop application."""
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import pipeline
from .capture import load_image, save_png
from .layout_detection import propose_layout
from .config import load_settings
from .identity import identify_paper
from .page_regions import prepare_regions
from .photo_layout import layout_from_boxes, parse_region_pairs, region_issue
from .providers.recognition_gemini import GeminiRecognitionProvider
from .schemas import AnswerKey, Layout
from .storage import read_model, write_json
from .telemetry import Audit


def process_paper(template, pages, key_path, config, output, notify, *, identify=False):
    def log(message):
        notify("log", message)

    stage = "Girdiler"
    try:
        settings = load_settings(config)
        layout = read_model(template / "layout.json", Layout)
        key = read_model(key_path, AnswerKey)
        if len(pages) != len(layout.pages):
            raise ValueError("Seçilen sayfa sayısı şablonla uyuşmuyor.")
        if layout.exam_id != key.exam_id or {q.id for q in layout.questions} != {q.question_id for q in key.questions}:
            raise ValueError("Cevap anahtarı ve şablon uyuşmuyor.")
        log(f"Tanıma · {settings.recognition.provider} / {settings.recognition.model}")
        log(f"Puanlama · {settings.grading.provider} / {settings.grading.model}")
        stages = [
            ("Hizalama", pipeline.align, (template, pages, output), {}),
            ("Cevap bölgeleri", pipeline.segment, (output,), {}),
            ("El yazısı tanıma", pipeline.recognize, (output, settings), {"progress": log}),
            ("Puanlama", pipeline.grade, (output, key_path, settings), {"progress": log}),
        ]
        if identify:
            stages.insert(1, ("Öğrenci bilgileri", identify_paper, (output, layout, settings.recognition, log), {}))
        for stage, operation, args, kwargs in stages:
            started = perf_counter()
            log(stage + " başladı")
            result = operation(*args, **kwargs)
            log(f"{stage} tamamlandı · {perf_counter()-started:.1f} sn")
            notify("published", output)
        notify("done", f"Tamamlandı · {result.pending} soru incelemede")
    except Exception as exc:
        # Validation and provider exceptions may contain private input data.
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        notify("failed", f"{stage} durdu · {reason}")


def process_photos(blank_path, student_path, key_path, config, output, notify, *,
                   review=None, always_review=False, rotation=None):
    try:
        notify("log", "Fotoğraflar hazırlanıyor")
        key = read_model(key_path, AnswerKey)
        ids = [question.question_id for question in key.questions]
        blank = load_image(blank_path)
        student = load_image(student_path)
        if rotation is not None:
            blank = cv2.rotate(blank, rotation)
            notify("log", "Boş fotoğraf seçilen yönde çevrildi")
        scale = min(1, 1834 / max(blank.shape[:2]))
        height, width = (round(size * scale) for size in blank.shape[:2])
        blank = cv2.resize(blank, (width, height), interpolation=cv2.INTER_AREA)
        layout = None
        candidates = [key_path.parent / "template/layout.json"]
        candidates.extend(output.parent.glob("**/template/layout.json"))
        for candidate in dict.fromkeys(candidates):
            try:
                existing = read_model(candidate, Layout)
                if (existing.exam_id == key.exam_id
                        and [q.id for q in existing.questions] == [q.question_id for q in key.questions]
                        and len(existing.pages) == 1
                        and np.array_equal(blank, load_image(candidate.parent / "blank-0.png"))):
                    layout = existing
                    notify("log", "Boş fotoğrafla birebir eşleşen şablon bulundu")
                    break
            except (OSError, ValueError, cv2.error):
                continue
        if layout is None:
            proposal = propose_layout([blank], key.exam_id)
            layout = proposal.layout
            if layout and [q.id for q in layout.questions] != [q.question_id for q in key.questions]:
                layout = None
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            scratch = Path(directory)
            proposed_boxes = None
            if layout is None:
                settings = load_settings(config).recognition
                if settings.provider == "gemini":
                    notify("log", "Boş formdaki soru ve cevap bölgeleri Gemini ile aranıyor")
                    provider = GeminiRecognitionProvider(settings)
                    encoded, png = cv2.imencode(".png", blank)
                    if not encoded:
                        raise ValueError("Boş fotoğraf kodlanamadı.")
                    layout_settings = settings.model_copy(update={"retries": max(3, settings.retries)})
                    audit = Audit(scratch, layout_settings, False, lambda message: notify("log", message))
                    correction = ""

                    def validate_regions(raw):
                        nonlocal correction, proposed_boxes
                        try:
                            proposed_boxes = parse_region_pairs(raw)
                            return layout_from_boxes(raw, key.exam_id, ids, width, height)
                        except ValueError as exc:
                            issue = str(exc)
                            correction = "Return the required number of ordered boxes in the requested format."
                            if issue.startswith(("Overlapping regions at question ", "Undersized answer at question ")):
                                position = int(issue.rsplit(" ", 1)[1])
                                instruction = ("Separate its prompt and answer vertically from adjacent boxes."
                                               if issue.startswith("Overlapping") else
                                               "Include its full blank writing area below the prompt.")
                                correction = f"Check question {position} in reading order. {instruction}"
                            notify("log", f"Boş form · {region_issue(exc)}")
                            raise

                    layout, error = audit.invoke(
                        0, "Boş form",
                        lambda: provider.locate_regions(png.tobytes(), len(ids),
                                                        timeout_seconds=settings.timeout_seconds,
                                                        correction=correction),
                        validate_regions,
                    )
                    if error:
                        notify("log", f"Otomatik bölge tespiti durdu · {error}")
                    else:
                        notify("log", "Boş form için otomatik şablon oluşturuldu")
            if review is not None and (always_review or layout is None):
                notify("log", "Bölge kontrolü bekleniyor")
                reviewed = review(blank, key.exam_id, ids, layout, proposed_boxes)
                if reviewed is None:
                    notify("failed", "Bölge kontrolü iptal edildi.")
                    return
                blank, layout = reviewed
                notify("log", "Soru ve cevap bölgeleri onaylandı")
            if layout is None:
                notify("failed", "Boş form bölgeleri otomatik olarak doğrulanamadı.")
                return
            scale = max(blank.shape[:2]) / max(student.shape[:2])
            student_height, student_width = (round(size * scale) for size in student.shape[:2])
            student = cv2.resize(student, (student_width, student_height), interpolation=cv2.INTER_AREA)
            save_png(scratch / "blank.png", blank)
            save_png(scratch / "student.png", student)
            write_json(scratch / "layout.json", layout)
            pipeline.create_template(scratch / "layout.json", [scratch / "blank.png"], scratch / "template")
            process_paper(scratch / "template", [scratch / "student.png"], key_path, config, output, notify)
    except (OSError, ValueError, cv2.error) as exc:
        notify("failed", f"Fotoğraflar hazırlanamadı · {type(exc).__name__}")


def process_page_sets(blank_specs, student_specs, key_path, config, output, notify, *,
                      review, always_review=False):
    if not blank_specs or len(blank_specs) != len(student_specs):
        notify("failed", "Boş ve doldurulmuş sayfa sayıları eşit olmalıdır.")
        return

    def load(spec, maximum, *, shrink_only=False):
        path, rotation = spec
        image = load_image(path)
        if rotation is not None:
            image = cv2.rotate(image, rotation)
        if not shrink_only or max(image.shape[:2]) > maximum:
            scale = maximum / max(image.shape[:2])
            height, width = (max(1, round(size * scale)) for size in image.shape[:2])
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        return image

    try:
        key = read_model(key_path, AnswerKey)
        settings = load_settings(config).recognition
        blanks = [load(spec, 1834, shrink_only=True) for spec in blank_specs]
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            scratch = Path(directory)
            layout = prepare_regions(blanks, key, settings, output.parent, scratch, notify,
                                     review, always_review)
            if layout is None:
                notify("failed", "Bölge seçimi iptal edildi veya tamamlanmadı.")
                return
            blank_paths, student_paths = [], []
            for index, (blank, spec) in enumerate(zip(blanks, student_specs, strict=True)):
                blank_path, student_path = scratch / f"blank-{index}.png", scratch / f"student-{index}.png"
                save_png(blank_path, blank)
                save_png(student_path, load(spec, max(blank.shape[:2])))
                blank_paths.append(blank_path)
                student_paths.append(student_path)
            write_json(scratch / "layout.json", layout)
            pipeline.create_template(scratch / "layout.json", blank_paths, scratch / "template")
            process_paper(scratch / "template", student_paths, key_path, config, output, notify, identify=True)
    except (OSError, ValueError, cv2.error) as exc:
        notify("failed", f"Sayfalar hazırlanamadı · {type(exc).__name__}")
