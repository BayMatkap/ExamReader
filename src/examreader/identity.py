"""Student identification stored separately from readings and grades."""
from typing import Annotated
from uuid import UUID

import cv2
from pydantic import StringConstraints

from .capture import load_image
from .preprocessing import visible_polygon
from .providers import build_image_reader
from .schemas import Alignment, Document, Model
from .segmentation import crop_region, fully_visible
from .storage import artifact, read_model, stage_dir, write_json
from .telemetry import Audit

IdentityText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class IdentityFields(Model):
    full_name: IdentityText | None = None
    class_name: IdentityText | None = None
    student_number: IdentityText | None = None
    needs_review: bool = True

    def complete(self):
        return all((self.full_name, self.class_name, self.student_number))


class StudentIdentity(Document):
    run_id: UUID
    fields: IdentityFields
    crop: str | None = None
    error: str | None = None


def identify_paper(root, layout, settings, progress=None, *, teacher_fields=None):
    provider = None
    if layout.identity_region:
        try:
            provider = build_image_reader(settings)
        except ValueError:
            if progress:
                progress("Kimlik otomatik okunamadı. Öğretmen incelemesi gerekiyor.")
    return read_student_identity(root, layout, settings, provider, progress, teacher_fields=teacher_fields)


def read_student_identity(root, layout, settings, provider=None, progress=None, *, teacher_fields=None):
    alignment = read_model(root / "alignment.json", Alignment)
    region = layout.identity_region
    fields, crop, error = IdentityFields(), None, "missing_identity_region"
    with stage_dir(root / "identity") as folder:
        if region:
            page = next(p for p in alignment.pages if p.page_id == region.page_id)
            if not page.aligned or not fully_visible(
                region.rect, visible_polygon(page.matrix, page.original_width, page.original_height)
            ):
                error = "identity_region_not_visible"
            else:
                image = crop_region(load_image(artifact(root, page.aligned)), region.rect)
                success, png = cv2.imencode(".png", image)
                if not success:
                    raise ValueError("Kimlik görüntüsü kodlanamadı")
                (folder / "crop.png").write_bytes(png.tobytes())
                crop = "identity/crop.png"
                error = "manual_identity_required"
                if provider:
                    found, error = Audit(folder, settings, False, progress).invoke(
                        0, "Kimlik",
                        lambda: provider.read_identity(png.tobytes(), timeout_seconds=settings.timeout_seconds),
                        IdentityFields.model_validate_json,
                    )
                    if found:
                        fields = found.model_copy(update={"needs_review": found.needs_review or not found.complete()})
        if teacher_fields is not None:
            edits = teacher_fields.model_dump(exclude={"needs_review"}, exclude_none=True)
            fields = fields.model_copy(update=edits)
            if not region or teacher_fields.complete():
                error = None
                fields.needs_review = not fields.complete()
        record = StudentIdentity(run_id=alignment.run_id, fields=fields, crop=crop, error=error)
        write_json(folder / "student.json", record)
    return record
