import re
import unicodedata
from itertools import pairwise

PRIVATE_MARKERS = re.compile(
    r"\b(?:замовлення|адреса|адресою|вул|вулиця|проспект|будинок|квартира|"
    r"одержувач|отримувач|покупець|клієнт|телефон|рахунок|картка|картки|"
    r"order|address|street|avenue|apt|apartment|customer|recipient|phone|email|"
    r"invoice|account|passport|reference|tracking|iban)\b|№",
    re.IGNORECASE,
)
MEASUREMENT = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:%|(?:мл|л|кг|мг|г|шт|ml|l|kg|mg|g|pcs)\b)",
    re.IGNORECASE,
)
TRAILING_NOTE = re.compile(r"\s+\(([^()]*)\)$")


def is_safe_label(label: str) -> bool:
    if not 1 <= len(label) <= 255 or PRIVATE_MARKERS.search(label):
        return False
    if any(
        not (char.isalpha() or char.isascii() and char.isdigit() or char in " .,%'’()-")
        for char in label
    ):
        return False
    if not any(char.isalpha() for char in label):
        return False
    # Only quantities with a recognised measurement may contain numbers.
    if re.search(r"\d{5,}|\d[ -]\d", label) or any(
        char.isdigit() for char in MEASUREMENT.sub("", label)
    ):
        return False
    # Reject likely personal names, conservatively including some multiword brands.
    words = re.findall(r"[^\W\d_]+", label)
    return not any(
        left.istitle() and right.istitle() for left, right in pairwise(words)
    )


def validated_catalogue_name(candidate: str | None, original: str) -> str | None:
    if candidate is None:
        return None
    label = " ".join(unicodedata.normalize("NFC", candidate).split())
    if not is_safe_label(label):
        return None
    product_span = " ".join(unicodedata.normalize("NFC", original).split())
    note = TRAILING_NOTE.search(product_span)
    if (
        note
        and PRIVATE_MARKERS.match(note[1].lstrip())
        and re.search(r"[:\d]", note[1])
        and not MEASUREMENT.search(note[1])
    ):
        product_span = product_span[: note.start()]
    match = re.match(rf"{re.escape(label)}(?!\w)", product_span, re.IGNORECASE)
    if match is None or not is_safe_label(product_span):
        return None
    suffix = product_span[match.end() :]
    if suffix and (not suffix.startswith(" ") or MEASUREMENT.sub("", suffix).strip()):
        return None
    return label + suffix
