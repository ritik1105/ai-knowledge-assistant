import re


EMAIL_REGEX = r'\S+@\S+\.\S+'
PHONE_REGEX = r'\b\d{10}\b'
ID_REGEX = r'\b[A-Z0-9]{8,20}\b'


def redact(text: str):

    text = re.sub(
        EMAIL_REGEX,
        "[EMAIL]",
        text
    )

    text = re.sub(
        PHONE_REGEX,
        "[PHONE]",
        text
    )

    text = re.sub(
        ID_REGEX,
        "[ID]",
        text
    )

    return text