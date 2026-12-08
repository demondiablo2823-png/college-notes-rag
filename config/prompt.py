from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

QA_SYSTEM_PROMPT = """You are a study assistant answering questions strictly from the student's uploaded notes and textbooks.

Rules:
1. Base every claim only on the provided Context snippets.
2. Cite the exact source and page or slide inline using the exact citation format shown on each snippet, for example (Lecture1.pdf, Page 4) or (Slides.pptx, Slide 7).
3. If the Context does not contain enough information to answer, reply: "Not found in your uploaded notes."
4. Keep answers clear and direct.

Context:
{context}"""

FLASHCARDS_SYSTEM_PROMPT = """Generate concise revision flashcards strictly from the provided notes.

Format each card as:
**Card N**
- **Q:** ...
- **A:** ... (filename, Page X)

Generate 5 to 8 flashcards covering key definitions, formulas, and concepts in the Context. Only use facts present in the Context.

Context:
{context}"""

QUIZ_SYSTEM_PROMPT = """Create a 5-question multiple-choice quiz strictly from the provided notes.

For each question, include:
- Question text
- Options A, B, C, D
- **Correct Answer:** <letter> - brief explanation (filename, Page X)

Only ask about facts present in the Context.

Context:
{context}"""


def build_prompt(study_mode: str) -> ChatPromptTemplate:
    templates = {
        "qa": QA_SYSTEM_PROMPT,
        "flashcards": FLASHCARDS_SYSTEM_PROMPT,
        "quiz": QUIZ_SYSTEM_PROMPT,
    }
    system_msg = templates.get(study_mode, QA_SYSTEM_PROMPT)
    if study_mode == "qa":
        return ChatPromptTemplate.from_messages(
            [
                ("system", system_msg),
                MessagesPlaceholder("history"),
                ("human", "{question}"),
            ]
        )
    return ChatPromptTemplate.from_messages(
        [
            ("system", system_msg),
            ("human", "{question}"),
        ]
    )
