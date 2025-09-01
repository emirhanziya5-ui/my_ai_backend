import os
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from openai import OpenAI
from gtts import gTTS
import shutil

# OpenAI API Key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()

# Speech → Text
def speech_to_text(audio_path):
    with open(audio_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f
        )
    return transcript.text

# Text → AI Response
def chat_with_ai(prompt):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# Text → Speech
def text_to_speech(text, output_file="response.mp3"):
    tts = gTTS(text=text, lang="tr")
    tts.save(output_file)
    return output_file

@app.post("/speech-to-speech/")
async def speech_to_speech(file: UploadFile = File(...)):
    audio_path = f"temp_{file.filename}"
    with open(audio_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    transcript = speech_to_text(audio_path)
    ai_response = chat_with_ai(transcript)
    output_audio = text_to_speech(ai_response, "response.mp3")

    return {
        "transcript": transcript,
        "response": ai_response,
        "audio_url": "/download-audio/"
    }

@app.get("/download-audio/")
async def download_audio():
    return FileResponse("response.mp3", media_type="audio/mpeg", filename="response.mp3")
