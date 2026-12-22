from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import EXAMPLES
from examreader import camera
from examreader.camera import Preview
from examreader.camera_session import CameraSession
from examreader.capture import load_image
from examreader.identity import IdentityFields
from examreader.page_regions import IDENTITY, layout_from_pages
from examreader.schemas import AnswerKey, Layout, Rect, Reply
from examreader.storage import read_model
from examreader.student_list import load_identity, update_identity
from examreader.viewer import PaperView


@pytest.fixture
def session(tmp_path_factory):
    current = CameraSession(tmp_path_factory.mktemp("cam"))
    yield current
    current.close()


def setup_session(session, demo, settings, count=1, automatic=False):
    blank = load_image(demo / "images/blank.png")
    source = read_model(demo / "template/layout.json", Layout)
    key = read_model(EXAMPLES / "synthetic/answer-key.json", AnswerKey)
    regions = {(0, "q1"): source.questions[0].answers[0].rect,
               (count-1, "q2"): source.questions[1].answers[0].rect}
    if automatic:
        regions[0, IDENTITY] = Rect(x=95, y=80, width=350, height=70)
    blanks = [blank] * count
    for image in blanks:
        session.capture(image)
    layout = layout_from_pages(blanks, key.exam_id, ["q1", "q2"], regions)
    session.set_template(blanks, layout, key, settings)
    return load_image(demo / "images/student.png")


def wait_for_result(session, expected):
    while True:
        run_id, kind, value = session.events.get(timeout=12)
        assert kind != "failed", value
        if kind == "done":
            assert run_id == expected.run_id == value.run_id
            return value


def test_three_page_retake_and_manual_identity(session, demo, settings, monkeypatch):
    monkeypatch.setattr("examreader.identity.build_image_reader", lambda _: pytest.fail("manual mode"))
    student = setup_session(session, demo, settings, count=3)
    session.capture(student)
    session.capture(student)
    with pytest.raises(ValueError):
        session.approve(IdentityFields())
    with pytest.raises(ValueError):
        session.finish()
    session.capture(student)
    old = session.pages.copy()
    replacement = student.copy()
    replacement[:55] = 50
    session.capture(replacement, replace=1)
    assert session.pages[::2] == old[::2]
    assert session.pages[1] != old[1]
    with pytest.raises(ValueError):
        session.capture(student)
    fields = IdentityFields(full_name="Örnek Öğrenci", class_name="9/B", student_number="008")
    job = session.approve(fields)
    session.finish()
    with pytest.raises(ValueError):
        session.capture(student)
    wait_for_result(session, job)
    paper = PaperView(job.output)
    assert [p.page_id for p in paper.alignment.pages] == ["p1", "p2", "p3"]
    for page, image in zip(paper.alignment.pages, [student, replacement, student], strict=True):
        assert np.array_equal(load_image(job.output / page.original), image)
    record = load_identity(paper)
    assert not record.fields.needs_review
    assert record.fields.student_number == "008"
    assert record.run_id == job.run_id


def test_out_of_order_identity_and_grades(session, demo, settings, monkeypatch):
    student = setup_session(session, demo, settings, automatic=True)
    first_request = Event()
    resume = Event()

    def read_identity(*args, **kwargs):
        if not first_request.is_set():
            first_request.set()
            assert resume.wait(15)
            name = "Birinci"
        else:
            name = "İkinci"
        return Reply(raw=IdentityFields(full_name=name, class_name="9/B", student_number="004",
                                        needs_review=False).model_dump_json())

    monkeypatch.setattr("examreader.identity.build_image_reader",
                        lambda _: SimpleNamespace(read_identity=read_identity))
    session.capture(student)
    first = session.approve(IdentityFields(student_number="001"))
    try:
        assert first_request.wait(10)
        assert not session.pages
        student[:15] = 220
        session.capture(student)
        second = session.approve(IdentityFields())
        assert first.number == 1 and second.number == 2
        assert first.run_id != second.run_id and first.pages != second.pages
        session.finish()
        wait_for_result(session, second)
    finally:
        resume.set()
    wait_for_result(session, first)
    for job, expected in ((first, ("Birinci", "001")), (second, ("İkinci", "004"))):
        paper = PaperView(job.output)
        assert paper.alignment.run_id == paper.reports["grading"].run_id == job.run_id
        fields = load_identity(paper).fields
        assert (fields.full_name, fields.student_number) == expected


def test_failed_identity_does_not_block_grading(session, demo, settings, monkeypatch):
    student = setup_session(session, demo, settings, automatic=True)

    def unavailable(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr("examreader.identity.build_image_reader",
                        lambda _: SimpleNamespace(read_identity=unavailable))
    session.capture(student)
    job = session.approve(IdentityFields())
    report = wait_for_result(session, job)
    assert report.provider == "mock" and report.questions[0].score is not None
    paper = PaperView(job.output)
    assert load_identity(paper).fields.needs_review
    update_identity(paper, IdentityFields(full_name="Çınar", class_name="9/A", student_number="001"))
    assert load_identity(paper).fields.full_name == "Çınar"


def test_camera_disconnect_releases_device_and_invalidates_frame():
    disconnect = Event()
    waiting = Event()
    released = Event()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    frames = iter([frame])

    def read():
        image = next(frames, None)
        if image is None:
            waiting.set()
            disconnect.wait(2)
        return image is not None, image

    def open_device(index, backend):
        assert (index, backend) == (2, 700)
        return SimpleNamespace(isOpened=lambda: True, read=read, set=lambda *_: True, release=released.set)

    preview = Preview(SimpleNamespace(index=2, backend=700), open_device)
    assert waiting.wait(2)
    assert preview.current() is frame
    disconnect.set()
    assert released.wait(2)
    assert preview.current() is None


def test_directshow_fallback_starts_after_opencv_releases_device(monkeypatch):
    device = SimpleNamespace(index=2, backend=700, name="Unity Video Capture")
    released = Event()
    connected = Event()

    def fallback(preview, name):
        assert released.is_set()
        assert name == device.name
        connected.set()

    monkeypatch.setattr(camera.Preview, "read_directshow", fallback)
    preview = Preview(device, lambda *_: SimpleNamespace(isOpened=lambda: False, release=released.set))
    preview.reader.join(2)
    assert connected.is_set()
