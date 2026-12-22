"""Private run artifacts. Publish each completed stage by a same-volume rename."""
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .schemas import Layout, Model


def write_json(path: Path, value):
    if isinstance(value, Layout) and value.schema_version == 1:
        value = value.model_dump(mode="json", exclude={"identity_region"})
    elif isinstance(value, Model):
        value = value.model_dump(mode="json")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_model(path: Path, model):
    return model.model_validate_json(path.read_bytes())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(root: Path, reference: str) -> Path:
    path = (root / reference).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact outside run directory")
    return path


@contextmanager
def stage_dir(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination.name}")
    with TemporaryDirectory(prefix=".examreader-", dir=destination.parent) as temporary:
        content = Path(temporary) / "stage"
        content.mkdir()
        yield content
        content.rename(destination)
