"""Refresh stakeholder presentation and PDF reports."""

from pathlib import Path
import json

from pptx import Presentation
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def replace_shape_text(shape, old_text: tuple[str, ...], new_text: str) -> None:
    if not hasattr(shape, "text_frame"):
        return
    for paragraph in shape.text_frame.paragraphs:
        for run in paragraph.runs:
            if any(marker in run.text for marker in old_text):
                run.text = new_text
                return


def refresh_presentation(project_dir: Path) -> None:
    path = project_dir / "reports" / "final_presentation.pptx"
    presentation = Presentation(path)
    summary = json.loads((project_dir / "reports" / "pipeline_summary.json").read_text())

    slide8 = presentation.slides[7]
    slide9 = presentation.slides[8]
    slide10 = presentation.slides[9]
    slide11 = presentation.slides[10]

    delivery_name = summary["delivery"]["best_model"]
    delivery_results = summary["delivery"]["results"][delivery_name]
    delivery_r2 = delivery_results.get("TunedR2", delivery_results["R2"])
    delivery_rmse = delivery_results.get("TunedRMSE", delivery_results["RMSE"])
    delivery_baseline = summary["delivery"]["baseline"]
    delivery_text = (
        f"Delivery: RMSE={delivery_rmse:.2f} vs baseline="
        f"{delivery_baseline['RMSE']:.2f} min (R2={delivery_r2:.3f})"
    )
    churn_results = summary["churn"]["results"]
    churn_name = summary["churn"]["best_model"]
    churn_auc = churn_results[churn_name]["ROC_AUC"]
    baseline_f1 = churn_results["AlwaysChurnBaseline"]["F1"]
    churn_text = f"Churn: best AUC={churn_auc:.3f}; all-churn baseline F1={baseline_f1:.3f}"

    for shape in slide8.shapes:
        replace_shape_text(
            shape,
            ("Four algorithms compared:", "Best tuned result:", "Best model:", "Best candidate:"),
            f"Best candidate: {delivery_name} R2={delivery_r2:.3f}, "
            f"RMSE={delivery_rmse:.2f}; mean baseline RMSE={delivery_baseline['RMSE']:.2f} min.",
        )
    for shape in slide9.shapes:
        replace_shape_text(
            shape,
            ("Four classifiers compared", "Best result:", "No useful signal:", "Best ROC-AUC="),
            f"Best ROC-AUC={churn_auc:.3f}; all-churn baseline F1={baseline_f1:.3f}",
        )
    for shape in slide10.shapes:
        replace_shape_text(
            shape,
            (
                "See reports/pipeline_summary.json and report metric files",
                "Delivery:",
            ),
            f"{delivery_text} | {churn_text}",
        )
    for shape in slide11.shapes:
        replace_shape_text(
            shape,
            ("Six pages",),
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
