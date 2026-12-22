"""Generate artificial exam images and a mock fixture bound to these exact crops."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from examreader.capture import save_png
from examreader.pipeline import align, create_template, segment
from examreader.providers.mock import Fixture, FixtureItem
from examreader.schemas import AnswerKey, Award, Doubt, Proposal, Segments, Transcript
from examreader.storage import read_model, stage_dir, write_json
from tempfile import TemporaryDirectory

EXAMPLES = Path(__file__).resolve().parent


def generate(output: Path):
    blank = np.full((1100, 850, 3), 255, dtype=np.uint8)
    ink = (30, 30, 30)
    def label(text, xy, scale=0.7):
        cv2.putText(blank, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 2, cv2.LINE_AA)

    label("FEN BILIMLERI", (56, 90), 1.25)
    label("ExamReader / sentetik form A", (56, 132))
    label("01   Buharlasmayi aciklayiniz.", (60, 225))
    label("02   Donmaya bir ornek veriniz.", (60, 645))
    label("Form A - Fen / Sayfa 1", (515, 1035))
    for top in (256, 676):
        cv2.rectangle(blank, (55, top), (795, top + 232), ink, 2)
    # Distinct printed registration detail distributed over the synthetic sheet.
    rng = np.random.default_rng(524)
    for x, y in [(55, 45), (747, 45), (55, 970), (747, 970)]:
        for row, col in zip(*np.where(rng.integers(0, 2, (7, 7))), strict=True):
            a, b = x + 5 * int(col), y + 5 * int(row)
            cv2.rectangle(blank, (a, b), (a+4, b+4), ink, -1)

    student = blank.copy()
    for text, xy in [("Su buhar olur.", (85, 360)), ("Buz", (85, 780))]:
        cv2.putText(student, text, xy, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.55,
                    (125, 60, 30), 2, cv2.LINE_AA)
    cv2.line(student, (83, 771), (183, 763), (125, 60, 30), 4)
    with stage_dir(output) as out:
        save_png(out / "blank.png", blank)
        save_png(out / "student.png", student)
        with TemporaryDirectory(dir=out) as work:
            temp = Path(work)
            create_template(EXAMPLES / "synthetic/layout.json", [out / "blank.png"], temp / "template")
            align(temp / "template", [out / "student.png"], temp / "paper")
            segment(temp / "paper")
            crops = read_model(temp / "paper/segments/segments.json", Segments)
        key = read_model(EXAMPLES / "synthetic/answer-key.json", AnswerKey)
        readings = [Transcript(status="read", text="Su buhar olur."),
                    Transcript(status="unreadable", text="[okunamadı]", doubts=[
                        Doubt(region_id="a2", excerpt="[okunamadı]", reason="Üzeri çizilmiş örnek.")])]
        proposals = [Proposal(awards=[Award(criterion_id="phase", score="2.5", reason="Gaz hâline geçiş belirtilmiş."),
                                      Award(criterion_id="surface", score=0, reason="Yüzey belirtilmemiş.")],
                              reason="Hâl değişimini açıklıyor.", needs_review=False),
                     Proposal(awards=[], reason="Öğretmen incelemesi gerekiyor.", needs_review=True)]
        items = []
        for crop, rubric, transcript, proposal in zip(crops.questions, key.questions, readings, proposals, strict=True):
            if crop.error:
                raise ValueError("Synthetic page alignment failed")
            items.append(FixtureItem(question_id=crop.question_id, region_ids=[s.id for s in crop.sources],
                                     image_hashes=[s.sha256 for s in crop.sources], transcript=transcript,
                                     rubric=rubric, proposal=proposal))
        write_json(out / "fixture.json", Fixture(items=items))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=EXAMPLES / "generated")
    generate(parser.parse_args().out)
