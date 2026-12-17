"""Ask Claude to read the reconstructed pen path."""
from __future__ import annotations

import base64

import cv2
import numpy as np

DEFAULT_MODEL = "claude-opus-5-5"

PROMPT = (
    "This image is the path a pen tip traced while someone wrote a short piece of text by hand. "
    "The path was reconstructed from video of the pen's motion, so it is rough: letters may be "
    "squashed, slanted, or joined by stray lines where the pen was lifted off the paper. "
    "{panels}"
    "Read the text. If you cannot be sure, give your single best reading. {form}"
)
TWO_PANELS = (
    "Panel A and Panel B show the same path; one of them is upside down. "
    "Use whichever panel reads as writing. "
)
FORM_TWO = "Reply on one line as `A: the text` or `B: the text`, naming the panel you read, with no quotes and no commentary."
FORM_ONE = "Reply with the text only, on one line, with no quotes and no commentary."


def read_trace(sheet: np.ndarray, both_ways: bool, model: str = DEFAULT_MODEL) -> tuple[str, str | None]:
    """Send the picture of the path to Claude. Returns (reading, panel it read: 'A', 'B' or None).

    The reading is '' if the model declines.
    """
    import re

    import anthropic

    ok, png = cv2.imencode(".png", sheet)
    if not ok:
        raise RuntimeError("could not encode the trace image")
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        output_config={"effort": "medium"},
        # If the model declines, the API re-runs the request on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.standard_b64encode(png.tobytes()).decode("ascii"),
                        },
                    },
                    {"type": "text", "text": PROMPT.format(panels=TWO_PANELS if both_ways else "",
                                                           form=FORM_TWO if both_ways else FORM_ONE)},
                ],
            }
        ],
    )
    if response.stop_reason == "refusal":
        return "", None
    text = " ".join(" ".join(block.text for block in response.content if block.type == "text").split())
    if both_ways:
        match = re.match(r"^`?\s*([AB])\s*:\s*(.*?)`?$", text)
        if match:
            return match.group(2).strip(), match.group(1)
    return text, None
