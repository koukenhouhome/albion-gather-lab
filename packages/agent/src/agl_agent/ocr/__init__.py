"""Reading text in fixed regions of the picture: target names and zone names (Issues #136, #92).

    uv run --group ocr python -m agl_agent.ocr   # accuracy and time on the labelled names

`TextReader` reads a region's picture only when it changes, on its own thread; `load_recognizer`
gives it the real model (ADR 0015), `agl_agent.ocr.testing` a fake one. `check_name` reads one
picture several ways, for whoever has to rely on the name (Issue #127). Only `ppocr` needs the
optional `ocr` dependency group, and only once it loads the model: importing this package works
without the group.

The text is a label for records. It takes no part in deciding whether there is a target or a
fight: `agl_agent.state` must not import this package (import-linter checks it).
"""

from agl_agent.ocr.check import (
    NAME_READINGS,
    PLAYER_NAME_PICTURE,
    TARGET_NAME_PICTURE,
    CheckedName,
    blank_plate,
    check_name,
    name_fits,
)
from agl_agent.ocr.name_plate import TARGET_NAME_RECT, prepare_name, target_name_image
from agl_agent.ocr.ppocr import MODEL_ID, OcrGroupMissingError, OcrModelError, load_recognizer
from agl_agent.ocr.reader import TextReader
from agl_agent.ocr.recognizer import (
    RecognizedChar,
    RecognizedText,
    RecognizerFactory,
    TextRecognizer,
)
from agl_agent.ocr.spelling import edit_distance

__all__ = [
    "MODEL_ID",
    "NAME_READINGS",
    "PLAYER_NAME_PICTURE",
    "TARGET_NAME_PICTURE",
    "TARGET_NAME_RECT",
    "CheckedName",
    "OcrGroupMissingError",
    "OcrModelError",
    "RecognizedChar",
    "RecognizedText",
    "RecognizerFactory",
    "TextReader",
    "TextRecognizer",
    "blank_plate",
    "check_name",
    "edit_distance",
    "load_recognizer",
    "name_fits",
    "prepare_name",
    "target_name_image",
]
