"""Text grading over an OpenAI-compatible Chat Completions endpoint."""
import json

from ..schemas import Reply, Rubric, Transcript
from .grading_gemini import SYSTEM_INSTRUCTION
from .openai_chat import OpenAICompatibleChat


class OpenAICompatibleGradingProvider(OpenAICompatibleChat):
    def grade(self, rubric: Rubric, student_answer: Transcript, *, source_hashes: tuple[str, ...],
              timeout_seconds: float) -> Reply:
        data = {
            "teacher_rubric": {
                "question": rubric.prompt, "reference_answer": rubric.reference,
                "maximum": str(rubric.maximum),
                "criteria": [criterion.model_dump(mode="json") for criterion in rubric.criteria],
            },
            "student_answer": {"status": student_answer.status, "text": student_answer.text},
        }
        messages = [
                {"role": "system", "content": SYSTEM_INSTRUCTION.replace(
                    "holds two separate JSON documents", "holds one JSON object with two separate fields")
                 + '\nOutput example: {"awards":[{"criterion_id":"example","score":"0",'
                   '"reason":"Gerekçe."}],"reason":"Gerekçe.","needs_review":false}. '
                   'Copy each rubric id to "criterion_id". Never name an output field "id".'},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]
        return self.complete_json(messages, timeout_seconds=timeout_seconds)
