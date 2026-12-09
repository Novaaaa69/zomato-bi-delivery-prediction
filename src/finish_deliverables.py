"""Refresh stakeholder presentation and PDF reports."""

from pathlib import Path

from pptx import Presentation
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def replace_shape_text(shape, old_text: str, new_text: str) -> None:
    if not hasattr(shape, "text_frame"):
        return
    for paragraph in shape.text_frame.paragraphs:
        for run in paragraph.runs:
            if old_text in run.text:
                run.text = run.text.replace(old_text, new_text)


def refresh_presentation(project_dir: Path) -> None:
    path = project_dir / "reports" / "final_presentation.pptx"
    presentation = Presentation(path)

    slide8 = presentation.slides[7]
    slide9 = presentation.slides[8]
    slide10 = presentation.slides[9]
    slide11 = presentation.slides[10]

    for shape in slide8.shapes:
        replace_shape_text(
            shape,
            "Four algorithms compared:",
            "Best tuned result: Random Forest R2=0.303, RMSE=8.85 min.",
        )
    for shape in slide9.shapes:
        replace_shape_text(
            shape,
            "Four classifiers compared",
            "Best result: Gradient Boosting F1=0.939",
        )
    for shape in slide10.shapes:
        replace_shape_text(
            shape,
            "See reports/pipeline_summary.json and report metric files",
            "Delivery: RF R2=0.303, RMSE=8.85 min | Churn: GB F1=0.939",
        )
    for shape in slide11.shapes:
        replace_shape_text(
            shape,
            "Six pages",
            "Six pages: Executive, Customer, Restaurant, Delivery, Sales, ML",
        )

    presentation.save(path)


def markdown_to_pdf(markdown_path: Path, pdf_path: Path, title: str) -> None:
    page = canvas.Canvas(str(pdf_path), pagesize=A4)
    _, height = A4
    page.setTitle(title)
    page.setFont("Helvetica-Bold", 16)
    page.drawString(40, height - 50, title)
    page.setFont("Helvetica", 9)
    y_position = height - 75

    for raw_line in markdown_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            y_position -= 8
            continue
        if y_position < 50:
            page.showPage()
            page.setFont("Helvetica", 9)
            y_position = height - 50
        page.drawString(40, y_position, line[:115])
        y_position -= 13

    page.save()


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    refresh_presentation(project_dir)
    markdown_to_pdf(
        project_dir / "reports" / "business_insights_report.md",
        project_dir / "reports" / "business_insights_report.pdf",
        "Zomato Business Insights Report",
    )
    markdown_to_pdf(
        project_dir / "reports" / "eda_report.md",
        project_dir / "reports" / "eda_report.pdf",
        "Zomato EDA Report",
    )


if __name__ == "__main__":
    main()
