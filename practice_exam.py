"""
Practice exam generation.

Two-step pipeline:
    1. extract_exam_format: read a sample/past practice exam and describe its *structure*
       (sections, question types, counts, point values, difficulty, style).
    2. generate_practice_exam: write brand-new questions from the student's notes that
       follow that structure.

The notes decide WHAT is asked; the practice exam decides HOW it is asked.
"""

import logging
import os
import uuid
from typing import List, Literal, Optional

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

QuestionType = Literal["mcq", "tf", "short_answer", "long_answer", "numeric"]

# Keep prompts inside the model's context window and keep costs predictable.
MAX_NOTES_CHARS = 60_000
MAX_EXAM_CHARS = 30_000
MAX_TOTAL_QUESTIONS = 40


# ---------------------------------------------------------------------------
# Schemas (shared contract with the Express server and frontend)
# ---------------------------------------------------------------------------


class SectionFormat(BaseModel):
    name: str = Field(description="Section heading, e.g. 'Part A: Multiple Choice'")
    question_type: QuestionType
    count: int = Field(description="Number of questions in this section")
    points_each: float = Field(description="Points per question (1 if not stated)")
    instructions: Optional[str] = Field(
        None, description="Instructions printed for this section, if any"
    )
    task: str = Field(
        description="What these questions make the student DO, e.g. 'recall a definition', "
        "'calculate a quantity from given numbers', 'multi-step problem: identify X then "
        "compute Y', 'interpret a scenario'. Be specific."
    )
    example_question: str = Field(
        description="One representative question from this section, copied closely"
    )


class ExamFormat(BaseModel):
    title: str = Field(description="Exam title, or a sensible one if none is given")
    time_limit_minutes: Optional[int] = None
    difficulty: Literal["easy", "medium", "hard"]
    style_notes: str = Field(
        description="How questions are phrased: e.g. computation-heavy, definitions, "
        "scenario-based, show-your-work, multi-part"
    )
    sections: List[SectionFormat]


class ExamQuestion(BaseModel):
    id: str = ""
    type: QuestionType
    prompt: str
    choices: Optional[List[str]] = Field(
        None, description="Answer options for mcq (4 options). Null for other types."
    )
    answer: str = Field(
        description="Correct answer. For mcq, the exact text of the correct choice. "
        "For tf, 'True' or 'False'. For open types, a model answer."
    )
    explanation: str = Field(description="Why the answer is correct, citing the notes")
    points: float
    topic: str = Field(description="Short topic label from the notes")


class ExamSection(BaseModel):
    name: str
    instructions: Optional[str] = None
    questions: List[ExamQuestion]


class PracticeExam(BaseModel):
    title: str
    instructions: Optional[str] = None
    time_limit_minutes: Optional[int] = None
    total_points: float = 0
    sections: List[ExamSection]


class _GeneratedSection(BaseModel):
    questions: List[ExamQuestion]


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------


def _llm(temperature: float) -> ChatOpenAI:
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=temperature,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    logger.warning(f"Truncating input from {len(text)} to {limit} characters")
    return text[:limit]


def extract_exam_format(exam_text: str) -> ExamFormat:
    """Describe the structure of a sample practice exam."""
    llm = _llm(temperature=0).with_structured_output(ExamFormat)
    prompt = (
        "You are analyzing a practice exam so a new exam can be written in the same format.\n"
        "Describe ONLY its structure, not its content. Group consecutive questions of the same "
        "type into one section. Count questions carefully. If point values are not shown, use 1. "
        "Map question types as: multiple choice -> mcq, true/false -> tf, fill-in/one-line -> "
        "short_answer, essay/proof/multi-step explanation -> long_answer, "
        "calculate-a-number -> numeric. For each section, note what cognitive task the "
        "questions demand (recall vs. calculation vs. multi-step problem solving) and copy "
        "one representative question.\n\n"
        f"PRACTICE EXAM:\n{_truncate(exam_text, MAX_EXAM_CHARS)}"
    )
    fmt = llm.invoke(prompt)

    # Guard against runaway counts from noisy PDFs.
    total = sum(s.count for s in fmt.sections)
    if total > MAX_TOTAL_QUESTIONS:
        scale = MAX_TOTAL_QUESTIONS / total
        for s in fmt.sections:
            s.count = max(1, int(s.count * scale))
    return fmt


def _generate_section(
    notes_text: str, fmt: ExamFormat, section: SectionFormat, avoid: List[str]
) -> List[ExamQuestion]:
    llm = _llm(temperature=0.7).with_structured_output(_GeneratedSection)
    avoid_block = "\n".join(f"- {p}" for p in avoid) or "(none yet)"
    prompt = (
        "Write exam questions for a student using ONLY the material in their notes.\n\n"
        f"Exam difficulty: {fmt.difficulty}\n"
        f"Overall style: {fmt.style_notes}\n"
        f"Section: {section.name}\n"
        f"What each question must make the student do: {section.task}\n"
        f"Example question from the real exam (match its style and difficulty, "
        f"NOT its content): {section.example_question}\n"
        f"Question type: {section.question_type}\n"
        f"Number of questions: exactly {section.count}\n"
        f"Points per question: {section.points_each}\n\n"
        "Rules:\n"
        "- Every question must be answerable from the notes, but should apply them "
        "(new numbers, new examples, new scenarios) the way the example does, not just "
        "restate a sentence from the notes.\n"
        "- Spread questions across different topics in the notes.\n"
        "- mcq: exactly 4 choices, one correct, 'answer' is the exact text of that choice.\n"
        "- tf: answer is 'True' or 'False', choices null.\n"
        "- numeric: answer is the final number with units if relevant.\n"
        "- Do not repeat these already-written questions:\n"
        f"{avoid_block}\n\n"
        f"NOTES:\n{_truncate(notes_text, MAX_NOTES_CHARS)}"
    )
    questions: List[ExamQuestion] = []
    for _attempt in range(2):  # one retry if the model returns malformed questions
        result = llm.invoke(prompt)
        questions += [q for q in result.questions if _is_valid(q, section.question_type)]
        if len(questions) >= section.count:
            break
    questions = questions[: section.count]
    for q in questions:
        q.type = section.question_type
        q.points = section.points_each
        if q.type != "mcq":
            q.choices = None
    return questions


def _is_valid(q: ExamQuestion, expected_type: str) -> bool:
    if expected_type == "mcq":
        return bool(q.choices) and len(q.choices) >= 3 and q.answer in q.choices
    if expected_type == "tf":
        return q.answer.strip().lower() in ("true", "false")
    return bool(q.answer.strip())


def generate_practice_exam(notes_text: str, exam_text: str) -> dict:
    """
    Full pipeline: learn the exam's format, then fill it with questions from the notes.

    Returns:
        dict: {"format": ExamFormat, "exam": PracticeExam} as plain dicts.
    """
    if not notes_text.strip():
        raise ValueError("No text could be extracted from the notes")
    if not exam_text.strip():
        raise ValueError("No text could be extracted from the practice exam")

    fmt = extract_exam_format(exam_text)
    logger.info(
        f"Exam format: {[(s.name, s.question_type, s.count) for s in fmt.sections]}"
    )

    sections: List[ExamSection] = []
    written: List[str] = []
    for section_fmt in fmt.sections:
        questions = _generate_section(notes_text, fmt, section_fmt, written)
        for q in questions:
            q.id = uuid.uuid4().hex[:8]
        written.extend(q.prompt for q in questions)
        sections.append(
            ExamSection(
                name=section_fmt.name,
                instructions=section_fmt.instructions,
                questions=questions,
            )
        )

    exam = PracticeExam(
        title=fmt.title,
        time_limit_minutes=fmt.time_limit_minutes,
        total_points=sum(q.points for s in sections for q in s.questions),
        sections=sections,
    )
    return {"format": fmt.model_dump(), "exam": exam.model_dump()}
