from .providers.base import GradingProvider
from .schemas import Grade, Proposal, Reading, Rubric, unique
from .telemetry import Audit


def grade_question(index: int, reading: Reading, rubric: Rubric, provider: GradingProvider,
                   audit: Audit) -> Grade:
    fields = dict(question_id=rubric.question_id, maximum=rubric.maximum)

    def review(reason):
        return Grade(**fields, score=None, status="needs_review", reason=reason)

    transcript = reading.transcript
    if reading.error or transcript is None:
        return review(reading.error or "missing_transcript")
    if transcript.status in {"uncertain", "unreadable"}:
        return review(transcript.status)
    limits = {c.id: c.maximum for c in rubric.criteria}

    def validate(raw):
        proposal = Proposal.model_validate_json(raw)
        ids = [a.criterion_id for a in proposal.awards]
        unique(ids)
        if set(ids) != set(limits) or any(a.score > limits[a.criterion_id] for a in proposal.awards):
            raise ValueError("Invalid criterion awards")
        return proposal

    def request():
        return provider.grade(rubric.model_copy(deep=True), transcript.model_copy(deep=True),
                              source_hashes=tuple(s.sha256 for s in reading.sources),
                              timeout_seconds=audit.settings.timeout_seconds)

    proposal, error = audit.invoke(index, rubric.question_id, request, validate)
    if error:
        return review(error)
    if proposal.needs_review:
        return Grade(**fields, score=None, status="needs_review", reason=proposal.reason,
                     awards=proposal.awards)
    return Grade(**fields, score=sum(a.score for a in proposal.awards), status="graded",
                 reason=proposal.reason, awards=proposal.awards)
