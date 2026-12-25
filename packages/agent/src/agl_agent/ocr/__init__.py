"""Reading text in fixed regions of the picture: target names now, zone names later (Issue #136).

    uv run --group ocr python -m agl_agent.ocr   # accuracy and time on the labelled names

`TextReader` reads a region's picture only when it changes, on its own thread; `load_recognizer`
gives it the real model (ADR 0015), `agl_agent.ocr.testing` a fake one. Only `ppocr` needs the
optional `ocr` dependency group, and only once it loads the model: importing this package works
without the group.

The text is a label for records. It takes no part in deciding whether there is a target or a
fight: `agl_agent.state` must not import this package (import-linter checks it).
"""

from agl_agent.ocr.name_plate import TARGET_NAME_RECT, prepare_name, target_name_image
from agl_agent.ocr.ppocr import MODEL_ID, OcrGroupMissingError, OcrModelError, load_recognizer
from agl_agent.ocr.reader import TextReader
from agl_agent.ocr.recognizer import RecognizedChar, RecognizedText, TextRecognizer

__all__ = [
    "MODEL_ID",
    "TARGET_NAME_RECT",
    "OcrGroupMissingError",
    "OcrModelError",
    "RecognizedChar",
    "RecognizedText",
    "TextReader",
    "TextRecognizer",
    "load_recognizer",
    "prepare_name",
    "target_name_image",
]
