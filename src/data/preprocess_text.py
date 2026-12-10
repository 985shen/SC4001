"""Clean transcript whitespace."""
import re

def preprocess_text(transcription:str) -> str:
    """Replace nonbreaking spaces and collapse extra whitespace."""
    if not isinstance(transcription, str):
        raise TypeError(f"Expected string, got {type(transcription).__name__} instead.")

    text = transcription.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text

if __name__ == "__main__":
    examples = ["\u00a0 Hello.",
                "  Excuse me!  ",
                "Are there   any questions?",]

    for example in examples:
        print(repr(preprocess_text(example)))