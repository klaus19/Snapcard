from pydantic import BaseModel
from typing import List

class Flashcard(BaseModel):
    question: str
    answer: str
    hint: str
    topic: str

class FlashcardSet(BaseModel):
    title: str
    subject: str
    total_cards: int
    flashcards: List[Flashcard]