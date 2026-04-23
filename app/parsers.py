"""
parsers.py – Extract text content from PowerPoint and Excel files.
"""
from __future__ import annotations

import base64
import io
from typing import Iterable
from typing import List

from openai import OpenAI
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx import Presentation
import openpyxl
import xlrd


def _describe_image_with_openai(image_bytes: bytes, api_key: str) -> str:
    """
    Extract visible text + a short semantic summary from an image.
    Returns an empty string on any failure so parsing can continue.
    """
    try:
        client = OpenAI(api_key=api_key)
        img_b64 = base64.b64encode(image_bytes).decode("ascii")
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You extract information from business document images. "
                        "Return concise plain text with two parts: "
                        "1) Visible text exactly as read when legible. "
                        "2) Brief semantic summary of chart/table/image meaning."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract readable text and describe the image."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    ],
                },
            ],
        )
        content = response.choices[0].message.content or ""
        return content.strip()
    except Exception:
        return ""


def parse_pptx(file_bytes: bytes, api_key: str | None = None) -> List[dict]:
    """
    Parse a PowerPoint file and return a list of slide dicts:
        {"source": "Slide N", "text": "<extracted text>"}
    """
    prs = Presentation(io.BytesIO(file_bytes))
    slides = []

    def iter_shapes(shapes: Iterable):
        for shape in shapes:
            # Grouped items contain nested shapes.
            if hasattr(shape, "shapes"):
                yield from iter_shapes(shape.shapes)
            else:
                yield shape

    for idx, slide in enumerate(prs.slides, start=1):
        texts = []
        image_count = 0
        for shape in iter_shapes(slide.shapes):
            if hasattr(shape, "has_text_frame") and shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    line = " ".join(run.text for run in para.runs).strip()
                    if line:
                        texts.append(line)
            # Tables inside slides
            if hasattr(shape, "has_table") and shape.has_table:
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        texts.append(" | ".join(cells))

            # Extract text/meaning from embedded images when API key is available.
            if api_key and getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE and hasattr(shape, "image"):
                image_count += 1
                # Keep parsing costs bounded on image-heavy decks.
                if image_count <= 3:
                    image_summary = _describe_image_with_openai(shape.image.blob, api_key)
                    if image_summary:
                        texts.append(f"Image {image_count}: {image_summary}")

        # Notes often include key speaker context.
        if slide.has_notes_slide:
            notes_text = (slide.notes_slide.notes_text_frame.text or "").strip()
            if notes_text:
                texts.append(f"Notes: {notes_text}")

        if texts:
            slides.append({"source": f"Slide {idx}", "text": "\n".join(texts)})
    return slides


def parse_xlsx(file_bytes: bytes, api_key: str | None = None) -> List[dict]:
    """
    Parse an Excel file and return a list of sheet dicts:
        {"source": "Sheet: <name>", "text": "<extracted text>"}
    """
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
    sheets = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows_text = []
        # Collect header row separately
        header = None
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) if c is not None else "" for c in row]
            non_empty = [c for c in cells if c]
            if not non_empty:
                continue
            if header is None:
                header = cells
                rows_text.append(" | ".join(cells))
            else:
                rows_text.append(" | ".join(cells))

        if api_key and hasattr(ws, "_images") and ws._images:
            for idx, img in enumerate(ws._images[:3], start=1):
                try:
                    image_bytes = img._data()
                except Exception:
                    image_bytes = b""

                if image_bytes:
                    image_summary = _describe_image_with_openai(image_bytes, api_key)
                    if image_summary:
                        rows_text.append(f"Embedded Image {idx}: {image_summary}")

        if rows_text:
            sheets.append({"source": f"Sheet: {sheet_name}", "text": "\n".join(rows_text)})
    return sheets


def parse_xls(file_bytes: bytes) -> List[dict]:
    """
    Parse a legacy .xls file and return a list of sheet dicts:
        {"source": "Sheet: <name>", "text": "<extracted text>"}
    """
    workbook = xlrd.open_workbook(file_contents=file_bytes)
    sheets = []
    for sheet in workbook.sheets():
        rows_text = []
        for row_idx in range(sheet.nrows):
            row_values = []
            for value in sheet.row_values(row_idx):
                if value is None:
                    row_values.append("")
                else:
                    row_values.append(str(value).strip())

            if any(row_values):
                rows_text.append(" | ".join(row_values))

        if rows_text:
            sheets.append({"source": f"Sheet: {sheet.name}", "text": "\n".join(rows_text)})

    return sheets


def parse_excel(file_bytes: bytes, suffix: str, api_key: str | None = None) -> List[dict]:
    """Parse .xlsx or .xls bytes with the appropriate backend."""
    if suffix == ".xlsx":
        return parse_xlsx(file_bytes, api_key=api_key)
    if suffix == ".xls":
        return parse_xls(file_bytes)

    raise ValueError(f"Unsupported excel extension: {suffix}")
