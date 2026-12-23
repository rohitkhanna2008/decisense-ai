"""Refresh the judging slides and append the exported research paper."""
from io import BytesIO
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
COMBINED = PAPER / "DeciSense_AI_Presentation_With_Paper.pdf"
SLIDES = [
    ("PROBLEM", "Average sound levels can hide short bursts", [
        "A horn can raise Lmax without greatly changing the nightly Leq.",
        "The index illustrates how an impulse term changes the score.",
        "The example is analytical. Sleep outcomes have not been validated."]),
    ("REGULATORY FRAMEWORK", "Use the zone and time window", [
        "Day / night limits in dB(A): silence 50 / 40, residential 55 / 45.",
        "Commercial 65 / 55, industrial 75 / 70.",
        "Interpolated exceedances are screening estimates. Verify in the field."]),
    ("ARCHITECTURE", "From audio to a corridor map", [
        "Python: quality checks, calibration, acoustic features and classification.",
        "Spatial engine: zone/time limits, index and nearest-neighbor interpolation.",
        "Streamlit processes uploads on the server. React uses bundled data."]),
    ("SIGNAL PROCESSING", "Five acoustic classes", [
        "The Python pipeline standardizes audio and extracts acoustic features.",
        "Classes include horns, traffic, piling, PA loudspeakers and ambient sound.",
        "The React audio check parses WAV metadata and displays sample profiles."]),
    ("CORE INDEX", "An illustrative impulse-weighted score", [
        "Base = 2 x max(0, Leq - limit).",
        "Impulse = 1.5 x max(0, Lmax - Leq - 10).",
        "S = min(100, W x (Base + Impulse)). W = 1.3 at night, 1 otherwise.",
        "At limit 55 and Leq 62.56: S = 19.7 without impulse; 49.8 at Lmax 88.0."]),
    ("GEOSPATIAL ENGINE", "Read the map as an estimate", [
        "The bundled map uses synthetic corridor logs and interpolated segments.",
        "Streamlit all-hours view: 117 of 150 logs exceed their zone/time limit.",
        "Mean index: 31.4/100. The React map counts visible street segments.",
        "Residents can flag hotspots for TNPCB and GCC to investigate."]),
    ("BENCHMARKS", "Synthetic evaluation only", [
        "Reported five-fold accuracy: 96.0%. Macro F1: 0.901. Sample size: 150.",
        "PA loudspeaker is weak at F1 0.625 and recall 0.455.",
        "Real-world accuracy remains unknown. Evaluate by recording session next."]),
    ("PRIVACY", "Audio handling depends on the interface", [
        "Streamlit uploads are processed on the server. Valid field clips can be saved.",
        "React WAV inspection runs in the browser.",
        "Obtain consent and manage server retention. On-device DSP is planned."]),
    ("ROADMAP", "Validate before deployment", [
        "Collect consented, calibrated field recordings with time and location.",
        "Evaluate classification across recording sessions and seasons.",
        "Study sleep outcomes before interpreting the index as a health measure."]),
    ("GEOGRAPHIC CONTEXT", "IPstack provides optional context", [
        "APILayer IPstack estimates location from a user-entered public IP.",
        "The live lookup succeeded on a public DNS test address.",
        "IP locations are approximate and cannot verify a recording location.",
        "Country profiles use a bundled snapshot. The lookup is optional."]),
    ("DASHBOARD ASSISTANT", "Ask about the current dashboard", [
        "The local guide explains metrics, the index, benchmarks and privacy.",
        "Optional DeepSeek responses use the synthetic dashboard summary.",
        "Questions and recent chat are sent to DeepSeek only when enabled.",
        "The live API returned HTTP 402 for insufficient balance. Local guide remains available."]),
    ("SOFTWARE VERIFICATION", "100 full test runs passed", [
        "100 runs each passed 36 tests, for 3,600 test executions.",
        "No test failures were observed across the 100 runs.",
        "External AI responses were mocked during automated testing.",
        "These runs verify software behavior. Field accuracy remains untested."]),
    ("DEMONSTRATION", "Explore the synthetic corridor", [
        "Open the map and select a segment to inspect Leq, Lmax and its limit.",
        "Compare the index examples and inspect the model limitations.",
        "Open Ask DeciSense AI to demonstrate the local guide.",
        "Dashboard: https://decisense-ai.streamlit.app/",
        "Field logger: run locally as described in README.md."]),
]

def build():
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=(900, 741.12))
    for n, (section, title, lines) in enumerate(SLIDES, 2):
        c.setFillColor(HexColor("#f5f7fa"))
        c.rect(0, 0, 900, 741.12, fill=1, stroke=0)
        c.setFillColor(HexColor("#14324b"))
        c.rect(0, 660, 900, 81.12, fill=1, stroke=0)
        c.setFillColor(HexColor("#ffffff"))
        c.setFont("Helvetica-Bold", 17)
        c.drawString(40, 691, f"{n:02d}  {section}")
        c.setFillColor(HexColor("#14324b"))
        c.setFont("Helvetica-Bold", 27)
        c.drawString(40, 617, title)
        y = 560
        for line in lines:
            c.setFillColor(HexColor("#ffffff"))
            c.roundRect(40, y-46, 820, 55, 9, fill=1, stroke=0)
            c.setFillColor(HexColor("#17374f"))
            c.setFont("Helvetica", 15)
            c.drawString(57, y-22, line)
            y -= 72
        if n == 2:
            c.drawImage(ImageReader(str(PAPER / "figures/fig4_analytical.png")),
                        205, 43, width=490, height=188, preserveAspectRatio=True)
        c.setFillColor(HexColor("#43576a"))
        c.setFont("Helvetica", 11)
        c.drawString(40, 20, "DeciSense AI | Synthetic demonstration | Field validation pending")
        c.drawRightString(860, 20, str(n))
        c.showPage()
    c.save()
    buf.seek(0)
    return buf

def main():
    original = PdfReader(BytesIO(COMBINED.read_bytes()))
    slides = PdfReader(build())
    paper = PdfReader(PAPER / "DeciSense_AI_Research_Paper.pdf")
    writer = PdfWriter()
    writer.add_page(original.pages[0])
    for page in slides.pages:
        writer.add_page(page)
    for page in paper.pages:
        writer.add_page(page)
    output = BytesIO()
    writer.write(output)
    COMBINED.write_bytes(output.getvalue())

if __name__ == "__main__":
    main()
