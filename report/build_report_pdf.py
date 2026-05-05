from pathlib import Path

from fpdf import FPDF


ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = ROOT / "report" / "REPORT_TEMPLATE.md"
REPORT_PDF = ROOT / "report" / "report.pdf"


def add_markdown_text(pdf: FPDF, text: str) -> None:
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            pdf.ln(3)
            continue
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.set_x(10)
            pdf.multi_cell(190, 8, line[2:])
            pdf.ln(1)
            continue
        if line.startswith("## "):
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_x(10)
            pdf.multi_cell(190, 7, line[3:])
            pdf.ln(1)
            continue
        if line.startswith("### "):
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_x(10)
            pdf.multi_cell(190, 6, line[4:])
            continue
        pdf.set_font("Helvetica", "", 10)
        if len(line) > 140:
            # Manual chunking avoids very slow layout on long unbroken tokens.
            chunks = [line[i : i + 140] for i in range(0, len(line), 140)]
            for chunk in chunks:
                pdf.set_x(10)
                pdf.multi_cell(190, 5, chunk)
        else:
            pdf.set_x(10)
            pdf.multi_cell(190, 5, line)


def add_figure_page(pdf: FPDF, title: str, image_path: Path) -> None:
    if not image_path.exists():
        return
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.multi_cell(0, 8, title)
    pdf.ln(2)
    # Fit image within page margins.
    x_margin = 10
    y = pdf.get_y()
    available_w = pdf.w - 2 * x_margin
    available_h = pdf.h - y - 15
    pdf.image(str(image_path), x=x_margin, y=y, w=available_w, h=available_h)


def main() -> None:
    text = REPORT_MD.read_text(encoding="utf-8")
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    add_markdown_text(pdf, text)

    figures = [
        ("Training Loss Curves", ROOT / "outputs" / "figures" / "loss_curves.png"),
        ("Training Dice Curves", ROOT / "outputs" / "figures" / "dice_metric_tf_curves.png"),
        ("Training IoU Curves", ROOT / "outputs" / "figures" / "iou_metric_tf_curves.png"),
        ("Qualitative Example 1", ROOT / "outputs" / "figures" / "qualitative_example_1.png"),
        ("Qualitative Example 2", ROOT / "outputs" / "figures" / "qualitative_example_2.png"),
        ("Qualitative Example 3", ROOT / "outputs" / "figures" / "qualitative_example_3.png"),
    ]
    for title, path in figures:
        add_figure_page(pdf, title, path)

    pdf.output(str(REPORT_PDF))
    print(f"Wrote {REPORT_PDF}")


if __name__ == "__main__":
    main()
