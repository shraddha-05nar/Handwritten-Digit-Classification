
from fastapi.responses import FileResponse
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError
from pathlib import Path
import tensorflow as tf
import numpy as np
import io

app = FastAPI(title="Digit Recognition API")

# Load the trained CNN once
model = tf.keras.models.load_model(
    Path(__file__).parent / "digit_cnn.keras"
)


def preprocess(image):

    # Convert image to grayscale
    image = image.convert("L")

    # Convert dark handwriting on light background
    # to the MNIST white-on-black format
    arr = np.asarray(image)

    border = np.concatenate([
        arr[0, :],
        arr[-1, :],
        arr[:, 0],
        arr[:, -1]
    ])

    if border.mean() > 127:
        image = ImageOps.invert(image)

    # Locate the handwritten digit
    arr = np.asarray(image)
    mask = arr > 30

    if not mask.any():
        raise ValueError("No visible digit detected.")

    rows, cols = np.where(mask)

    image = image.crop((
        cols.min(),
        rows.min(),
        cols.max() + 1,
        rows.max() + 1
    ))

    # Resize digit while preserving proportions
    image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Center the digit on a 28 x 28 image
    canvas = Image.new("L", (28, 28), 0)

    canvas.paste(
        image,
        (
            (28 - image.width) // 2,
            (28 - image.height) // 2
        )
    )

    # Normalize pixel values
    image = np.array(canvas, dtype=np.float32) / 255.0

    # Match the trained CNN input shape
    image = image.reshape(1, 28, 28, 1)

    return image


@app.get("/")
def home():
    return FileResponse(
        Path(__file__).parent / "index.html"
    )


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    contents = await file.read(5_000_001)

    if len(contents) > 5_000_000:
        raise HTTPException(
            status_code=413,
            detail="Image must be under 5 MB."
        )

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
        processed = preprocess(image)

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image with a visible digit."
        )

    probabilities = model.predict(
        processed, verbose=0
    )[0]

    predicted_digit = int(np.argmax(probabilities))

    return {
        "digit": predicted_digit,
        "confidence": float(probabilities[predicted_digit]),
        "probabilities": probabilities.tolist()
    }
