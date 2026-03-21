import anthropic
import base64
import json
import re
import io
from PIL import Image
from models import Flashcard, FlashcardSet


def encode_image_to_base64(image_bytes: bytes) -> str:
    return base64.standard_b64encode(image_bytes).decode("utf-8")


def compress_image(image_bytes: bytes, max_size_mb: float = 4.5) -> tuple[bytes, str]:
    max_bytes = int(max_size_mb * 1024 * 1024)

    img = Image.open(io.BytesIO(image_bytes))

    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    # Step 1: Resize if resolution is too high (camera photos are often 4000x3000+)
    max_dimension = 2048
    if max(img.size) > max_dimension:
        img.thumbnail((max_dimension, max_dimension), Image.LANCZOS)

    # Step 2: Try compressing with decreasing quality
    for quality in range(85, 25, -10):
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        compressed_bytes = buffer.getvalue()
        if len(compressed_bytes) <= max_bytes:
            return compressed_bytes, "image/jpeg"

    # Step 3: If still too large, resize further
    while True:
        width, height = img.size
        img = img.resize((width // 2, height // 2), Image.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=60)
        compressed_bytes = buffer.getvalue()
        if len(compressed_bytes) <= max_bytes or max(img.size) < 256:
            return compressed_bytes, "image/jpeg"


def generate_flashcards(image_bytes: bytes, image_media_type: str = "image/jpeg") -> FlashcardSet:
    client = anthropic.Anthropic()

    # Compress image if needed (Claude limit is 5MB)
    image_bytes, image_media_type = compress_image(image_bytes)

    image_data = encode_image_to_base64(image_bytes)

    system_prompt = """You are a smart study assistant that helps students prepare for exams.
    
Your job is to:
1. Read the provided image of a textbook/notes page
2. Identify the most exam-important content (definitions, formulas, key concepts, dates, important terms)
3. Generate concise, clear flashcards from that content
4. Each flashcard should test ONE specific concept

Rules for good flashcards:
- Questions should be clear and specific
- Answers should be concise (1-3 sentences max)
- Include a short hint that guides without giving away the answer
- Group cards by topic when possible
- Focus on what a student NEEDS to know for an exam, not every small detail

Always respond with valid JSON only, no extra text."""

    user_prompt = """Look at this page from a textbook or study material.

Extract the most important exam-relevant content and generate flashcards.

Respond ONLY with this exact JSON format:
{
  "title": "Topic title from the page",
  "subject": "Subject area (e.g., Biology, History, Math)",
  "total_cards": <number>,
  "flashcards": [
    {
      "question": "Clear exam-style question",
      "answer": "Concise and accurate answer",
      "hint": "A short hint without giving away the answer",
      "topic": "Sub-topic this card belongs to"
    }
  ]
}"""

    message = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=2000,
        system=system_prompt,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": image_media_type,
                            "data": image_data,
                        },
                    },
                    {
                        "type": "text",
                        "text": user_prompt
                    }
                ],
            }
        ],
    )

    response_text = message.content[0].text

    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if not json_match:
        raise ValueError("Agent did not return valid JSON")

    data = json.loads(json_match.group())

    flashcards = [
        Flashcard(
            question=card["question"],
            answer=card["answer"],
            hint=card["hint"],
            topic=card["topic"]
        )
        for card in data["flashcards"]
    ]

    return FlashcardSet(
        title=data["title"],
        subject=data["subject"],
        total_cards=data["total_cards"],
        flashcards=flashcards
    )