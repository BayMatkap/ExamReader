import hashlib
from pathlib import Path

from .providers.base import ImageInput, RecognitionProvider
from .schemas import Crops, Reading, Transcript
from .storage import artifact
from .telemetry import Audit


def recognize_question(root: Path, index: int, crops: Crops, provider: RecognitionProvider,
                       audit: Audit, *, prompt_images: tuple[ImageInput, ...] = ()) -> Reading:
    data = crops.model_dump()
    if crops.error:
        return Reading(**data, transcript=None)
    images = []
    for source in crops.sources:
        path = artifact(root, source.image)
        png = path.read_bytes()
        if hashlib.sha256(png).hexdigest() != source.sha256:
            raise ValueError("Source image digest mismatch")
        images.append(ImageInput(source.id, png))
    region_ids = {image.region_id for image in images}

    def validate(raw):
        result = Transcript.model_validate_json(raw)
        for doubt in result.doubts:
            if doubt.region_id not in region_ids or not doubt.excerpt or doubt.excerpt not in result.text:
                raise ValueError("Unlinked uncertainty annotation")
        return result

    def request():
        if prompt_images:
            return provider.recognize(crops.question_id, tuple(images), prompt_images=prompt_images,
                                      timeout_seconds=audit.settings.timeout_seconds)
        return provider.recognize(crops.question_id, tuple(images),
                                  timeout_seconds=audit.settings.timeout_seconds)

    result, error = audit.invoke(index, crops.question_id, request, validate)
    data["error"] = error
    return Reading(**data, transcript=result)
