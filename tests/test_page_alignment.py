import cv2
from types import SimpleNamespace
import numpy as np
import pytest

from examreader.capture import load_image
from examreader.camera_session import CameraSession
from examreader.camera_view import propose_pages
from examreader.identity import IdentityFields
from examreader.page_alignment import CaptureError, check_capture, regions_on
from examreader.page_regions import IDENTITY, layout_from_pages
from examreader.schemas import AnswerKey, Layout, Rect, Reply
from examreader.storage import read_model
from conftest import EXAMPLES


def photograph(page, size, angle=0):
    w, h = size
    center = np.float32([w / 2, h / 2])
    shape = np.float32([[-.31, -.43], [.30, -.40], [.35, .42], [-.32, .44]])
    rotation = cv2.getRotationMatrix2D((0, 0), angle, min(size))[:, :2]
    corners = np.float32(shape @ rotation.T + center)
    height, width = page.shape[:2]
    src = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    matrix = cv2.getPerspectiveTransform(src, corners)
    return cv2.warpPerspective(page, matrix, size, borderValue=(65, 64, 62)), matrix


@pytest.mark.parametrize("size, angle", [((1280, 720), 0), ((1080, 1920), 180),
                                         ((3840, 2160), 90), ((720, 1280), -5)])
def test_mixed_resolution_registration(demo, size, angle):
    layout = read_model(demo / "template/layout.json", Layout)
    rects = regions_on(layout, 0)
    blank, target = photograph(load_image(demo / "images/blank.png"), (1920, 1080))
    photo, source = photograph(load_image(demo / "images/student.png"), size, angle)
    photo = cv2.imdecode(cv2.imencode(".jpg", photo)[1], cv2.IMREAD_COLOR)
    boxes = []
    for r in rects:
        corners = np.float32([[[x, y] for x in (r.x, r.x+r.width) for y in (r.y, r.y+r.height)]])
        x, y, width, height = cv2.boundingRect(cv2.perspectiveTransform(corners, target))
        boxes.append(Rect(x=x, y=y, width=width, height=height))
    result = check_capture(photo, blank, boxes)
    for r in rects:
        points = np.float32([[[x, y] for x in (r.x, r.x+r.width) for y in (r.y, r.y+r.height)]])
        recovered = cv2.perspectiveTransform(points, np.asarray(result.matrix) @ source)
        expected = cv2.perspectiveTransform(points, target)
        assert np.linalg.norm(recovered - expected, axis=2).max() < 5


def test_reject_clipped_blurred_and_wrong_pages(demo):
    source = load_image(demo / "images/blank.png")
    blank, _ = photograph(source, (1280, 720))
    wrong = source.copy()
    wrong[155:900] = 255
    for y in range(200, 850, 100):
        cv2.putText(wrong, "BASKA SORU", (140, y), 0, 1.5, (0, 0, 0), 3)
    for photo in (blank[140:], cv2.GaussianBlur(blank, (51, 51), 10),
                  photograph(wrong, (1280, 720))[0]):
        with pytest.raises(CaptureError):
            check_capture(photo, blank)


def test_local_checks_preserve_page_order_and_retake(demo, settings, tmp_path_factory, monkeypatch):
    def unexpected_call(*args):
        pytest.fail("Page checks must be local")

    monkeypatch.setattr("examreader.page_regions.build_image_reader", unexpected_call)
    key = read_model(EXAMPLES / "synthetic/answer-key.json", AnswerKey)
    session = CameraSession(tmp_path_factory.mktemp("local"))
    try:
        blank, _ = photograph(load_image(demo / "images/blank.png"), (1280, 720))
        student, _ = photograph(load_image(demo / "images/student.png"), (1920, 1080))
        session.capture(blank)
        images, exam_id, ids, _ = propose_pages(session.pages, key, settings, session.scratch)
        regions = {(0, "q1"): Rect(x=490, y=205, width=300, height=90),
                   (0, "q2"): Rect(x=490, y=446, width=300, height=80)}
        layout = layout_from_pages(images, exam_id, ids, regions)
        session.set_template(images, layout, key, settings)
        with pytest.raises(CaptureError):
            session.capture(student[240:])
        with pytest.raises(ValueError):
            session.approve(IdentityFields())
        session.capture(student)
        accepted = session.pages.copy()
        with pytest.raises(CaptureError):
            session.capture(student[240:], replace=0)
        assert session.pages == accepted
        assert session.checked[accepted[0]].matrix is not None
    finally:
        session.close()


def test_optional_blank_page_analysis_and_log(demo, settings, tmp_path, monkeypatch):
    def locate(png, ids, *, first_page, timeout_seconds):
        assert first_page and timeout_seconds > 0
        return Reply(raw='{"answers":[{"question_id":"q1","box":[250,100,400,900]}],'
                         '"identity":[60,100,140,750]}')

    monkeypatch.setattr("examreader.page_regions.build_image_reader",
                        lambda _: SimpleNamespace(locate_page=locate))
    key = read_model(EXAMPLES / "synthetic/answer-key.json", AnswerKey)
    messages = []
    *_, boxes = propose_pages([demo / "images/blank.png"], key, settings, tmp_path,
                              use_model=True, notify=lambda _, text: messages.append(text))
    assert (0, IDENTITY) in boxes and (0, "q1") in boxes
    assert "Kimlik kutusu bulundu" in messages[-1]
