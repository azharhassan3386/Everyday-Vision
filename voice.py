"""Offline text-to-speech and optional speech recognition."""
import pyttsx3

_engine = pyttsx3.init()
_engine.setProperty("rate", 165)


def speak(text: str):
    _engine.say(text)
    _engine.runAndWait()


def describe(names):
    if not names:
        return "I don't see anything I recognize."
    if len(names) == 1:
        return f"I can see a {names[0]}."
    return "I can see " + ", ".join(names[:-1]) + f" and {names[-1]}."


def listen():
    """Returns recognized text from the microphone, or '' on failure."""
    import speech_recognition as sr
    rec = sr.Recognizer()
    with sr.Microphone() as src:
        rec.adjust_for_ambient_noise(src, duration=0.5)
        audio = rec.listen(src, phrase_time_limit=4)
    try:
        return rec.recognize_google(audio).lower()
    except Exception:
        return ""
