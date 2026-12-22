"""An approved camera paper owns its page order, output path and event stream."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from time import strftime
from uuid import UUID, uuid4

from . import pipeline
from .capture import load_image, save_png
from .config import Settings
from .identity import IdentityFields, identify_paper, read_student_identity
from .page_alignment import check_capture, regions_on
from .preprocessing import Registration
from .schemas import AnswerKey, Layout
from .storage import write_json


@dataclass(frozen=True)
class PaperJob:
    run_id: UUID
    number: int
    pages: tuple[Path, ...]
    output: Path
    fields: IdentityFields
    registrations: tuple[Registration, ...]


class CameraSession:
    def __init__(self, runs: Path):
        runs.mkdir(parents=True, exist_ok=True)
        self.runs = runs
        self.temporary = TemporaryDirectory(dir=runs, prefix=".camera-")
        self.scratch = Path(self.temporary.name)
        self.template = self.scratch / "template"
        self.key_path = self.scratch / "answer-key.json"
        self.layout = None
        self.settings = None
        self.pages = []
        self.jobs = {}
        self.checked = {}
        self.events = Queue()
        self.workers = ThreadPoolExecutor(max_workers=2)
        self.finished = False

    def capture(self, image, replace=None):
        if self.finished:
            raise ValueError("Çekim sona erdi.")
        if replace is not None and not 0 <= replace < len(self.pages):
            raise ValueError("Sayfa seçin.")
        if replace is None and self.layout and len(self.pages) >= len(self.layout.pages):
            raise ValueError("Tüm sayfalar çekildi.")
        index = len(self.pages) if replace is None else replace
        if self.layout:
            blank = load_image(self.template / f"blank-{index}.png")
            registration = check_capture(image, blank, regions_on(self.layout, index))
        else:
            registration = check_capture(image)
        # Never overwrite an approved file, even when a retake fails halfway.
        path = self.scratch / f"{uuid4().hex}.png"
        save_png(path, image)
        if registration:
            self.checked[path] = registration
        if replace is None:
            self.pages.append(path)
        else:
            previous = self.pages[replace]
            self.pages[replace] = path
            self.checked.pop(previous, None)
            previous.unlink(missing_ok=True)

    def remove_last(self):
        if self.pages:
            path = self.pages.pop()
            self.checked.pop(path, None)
            path.unlink(missing_ok=True)

    def set_template(self, blanks, layout: Layout, key: AnswerKey, settings: Settings):
        if self.layout or self.finished or len(blanks) != len(self.pages):
            raise ValueError("Şablon oturumla uyuşmuyor.")
        if key.exam_id != layout.exam_id or [q.question_id for q in key.questions] != [q.id for q in layout.questions]:
            raise ValueError("Şablon cevap anahtarıyla uyuşmuyor.")
        paths = []
        for index, image in enumerate(blanks):
            path = self.scratch / f"blank-{index}.png"
            save_png(path, image)
            paths.append(path)
        write_json(self.key_path, key)
        write_json(self.scratch / "layout.json", layout)
        pipeline.create_template(self.scratch / "layout.json", paths, self.template)
        self.layout = layout
        self.settings = settings
        self.pages = []

    def approve(self, fields: IdentityFields):
        if self.finished or not self.layout or len(self.pages) != len(self.layout.pages):
            raise ValueError("Tüm sayfaları tamamlayın.")
        run_id = uuid4()
        number = len(self.jobs) + 1
        output = self.runs / f"kagit-{strftime('%Y%m%d-%H%M%S')}-{number:03d}-{run_id.hex[:8]}"
        job = PaperJob(run_id, number, tuple(self.pages), output, fields.model_copy(),
                       tuple(self.checked[path] for path in self.pages))
        self.workers.submit(self.process, job)
        self.jobs[run_id] = job
        self.checked.clear()
        self.pages = []
        return job

    def process(self, job):
        def send(kind, value):
            self.events.put((job.run_id, kind, value))

        stage = "Hizalama"
        try:
            send("stage", stage)
            pipeline.align(self.template, list(job.pages), job.output, run_id=job.run_id,
                           registrations=job.registrations)
            stage = "Kimlik"
            send("stage", stage)
            try:
                record = identify_paper(job.output, self.layout, self.settings.recognition,
                                        teacher_fields=job.fields)
            except Exception:
                # Even a broken crop or an unexpected adapter error is local to identity.
                manual = self.layout.model_copy(update={"identity_region": None})
                record = read_student_identity(job.output, manual, self.settings.recognition,
                                               teacher_fields=job.fields)
            send("identity", record)
            stage = "Cevap bölgeleri"
            send("stage", stage)
            pipeline.segment(job.output)
            stage = "Okuma"
            send("stage", stage)
            pipeline.recognize(job.output, self.settings)
            stage = "Puanlama"
            send("stage", stage)
            report = pipeline.grade(job.output, self.key_path, self.settings)
            send("done", report)
        except Exception:
            # Exceptions may contain student data or provider response bodies.
            send("failed", stage)

    def finish(self):
        if self.pages:
            raise ValueError("Çekilmiş sayfalar onay bekliyor.")
        self.finished = True
        self.workers.shutdown(wait=False)

    def close(self):
        self.workers.shutdown(wait=True)
        self.temporary.cleanup()
