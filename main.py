from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from agent import generate_flashcards
from models import FlashcardSet

load_dotenv()

app = FastAPI(
    title="SnapCard API",
    description="AI-powered flashcard generator from images",
    version="1.0.0"
)

# Allow Android app to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "SnapCard backend is running!"}


@app.post("/generate-flashcards", response_model=FlashcardSet)
async def generate_flashcards_from_image(
    image: UploadFile = File(..., description="Photo of a textbook page or notes")
):
    """
    Main endpoint — Android app sends an image, gets back flashcards.
    
    Steps:
    1. Receive image from Android app
    2. Pass to AI agent
    3. Return structured flashcards
    """

    # Validate file type
    if image.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG, or WEBP images are supported"
        )

    # Read image bytes
    image_bytes = await image.read()

    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty image file")

    # Determine media type
    media_type = image.content_type

    # Call the AI agent
    try:
        flashcard_set = generate_flashcards(image_bytes, media_type)
        return flashcard_set

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")