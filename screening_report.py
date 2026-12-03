"""In-memory PDF export of an already completed screening."""

from datetime import datetime
from io import BytesIO
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

from ui_content import tr

DHAKA = ZoneInfo("Asia/Dhaka")


def report_font() -> Path:
    """Use an installed font; distribute only the subset embedded in the PDF."""
    override = os.environ.get("GUAVACARE_REPORT_FONT")
    candidates = [Path(override)] if override else [
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "Nirmala.ttc",
        Path("/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Install Nirmala UI or set GUAVACARE_REPORT_FONT.")


def build_report(image: Image.Image, lang: str, timestamp: datetime,
                 heading: str, guidance: str, predictions: list[str], *, mode: str, primary: str) -> bytes:
    from fontTools.ttLib import TTFont
    from fpdf import FPDF

    font = report_font()
    title = tr(lang, "report_title")
    university = tr(lang, "university")
    disclaimer = tr(lang, "disclaimer")
    local_time = timestamp.astimezone(DHAKA)
    stamp = f"{tr(lang, 'report_time')} · {local_time.isoformat(sep=' ', timespec='seconds')} (Asia/Dhaka)"
    lines = ["GuavaCare AI", title, university, stamp, mode, primary, heading, guidance, *predictions, disclaimer]
    with TTFont(font, fontNumber=0, lazy=True) as face:
        if face["OS/2"].fsType & (0x0002 | 0x0100 | 0x0200):
            raise ValueError("The selected font does not permit subset embedding.")
        cmap = face.getBestCmap()
        if any(ord(c) not in cmap for line in lines for c in line if not c.isspace()):
            raise ValueError("The selected font lacks characters used in this report.")

    pdf = FPDF()
    pdf.set_title(f"GuavaCare AI - {title}")
    pdf.set_lang(lang)
    pdf.set_margins(17, 16, 17)
    pdf.set_auto_page_break(True, 16)
    pdf.add_page()
    pdf.add_font("Report", fname=font)
    def paragraph(value: str, size: int, height: float) -> None:
        # An initial Latin model ID can make HarfBuzz guess Latin for a mixed line.
        # Select Bengali shaping for its vowel signs and conjuncts in these lines.
        bengali = any("\u0980" <= char <= "\u09ff" for char in value)
        pdf.set_text_shaping(True, direction="ltr", script="beng" if bengali else "latn",
                             language="bn" if bengali else "en")
        pdf.set_font("Report", size=size)
        pdf.multi_cell(0, height, value, new_x="LMARGIN", new_y="NEXT")

    pdf.set_text_color(27, 76, 53)
    paragraph("GuavaCare AI", 20, 10)
    paragraph(title, 15, 9)
    paragraph(university, 11, 7)
    paragraph(stamp, 10, 7)
    pdf.ln(3)
    photo = image.convert("RGB")
    photo.thumbnail((1200, 1000), Image.Resampling.LANCZOS)
    encoded = BytesIO()
    photo.save(encoded, "JPEG", quality=88)
    scale = min(pdf.epw / photo.width, 63 / photo.height)
    pdf.image(encoded, w=photo.width * scale, h=photo.height * scale)
    pdf.ln(4)
    paragraph(mode, 12, 8)
    paragraph(primary, 14, 9)
    for title_line in heading.split(" / "):
        paragraph(title_line, 14, 9)
    pdf.set_text_color(30, 48, 40)
    paragraph(guidance, 11, 7)
    pdf.ln(3)
    for line in predictions:
        paragraph(line, 10, 6)
    pdf.ln(4)
    paragraph(disclaimer, 10, 7)
    return bytes(pdf.output())
