from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(r"c:\Users\zenteiq\Downloads\ecg_hybrid_edge_cloud_project")
OUT_DIR = ROOT / "documentation"
OUT_DIR.mkdir(exist_ok=True)
DOCX_PATH = OUT_DIR / "ECG_Hybrid_HLD_LLD.docx"
HLD_IMAGE = OUT_DIR / "system_architecture.png"


def create_architecture_image():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_facecolor("#F4F7F6")

    boxes = {
        "source": (0.4, 3.0, 2.2, 1.2, "ECG SOURCE", "Synthetic beats or\nECG image upload"),
        "frontend": (3.2, 3.0, 2.2, 1.2, "BROWSER FRONTEND", "HTML / CSS / JavaScript\nDashboard and image preview"),
        "backend": (6.0, 3.0, 2.2, 1.2, "PYTHON HTTP API", "app.py\nStream / Evaluate / Upload"),
        "pipeline": (8.8, 3.0, 2.2, 1.2, "HYBRID PIPELINE", "Edge-first routing\nconfidence threshold: 0.90"),
        "edge": (11.2, 4.4, 2.2, 1.2, "EDGE MODEL", "10 features\nLogistic Regression"),
        "cloud": (11.2, 1.6, 2.2, 1.2, "CLOUD MODEL", "200-point waveform\nRandom Forest: 200 trees"),
        "storage": (6.0, 0.6, 2.2, 0.9, "ARTIFACTS", "joblib models\nplots and uploads"),
    }

    colors = {
        "source": "#E6F3EF", "frontend": "#DCE8F2", "backend": "#E6F3EF",
        "pipeline": "#FFF1D6", "edge": "#DDF1E8", "cloud": "#F3DEDD",
        "storage": "#ECEFF1",
    }

    for key, (x, y, w, h, title, detail) in boxes.items():
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                               facecolor=colors[key], edgecolor="#52645E", linewidth=1.4)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#17352B")
        ax.text(x + w / 2, y + h * 0.30, detail, ha="center", va="center",
                fontsize=8.2, color="#3F514A", linespacing=1.3)

    def arrow(x1, y1, x2, y2, label=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#2F6F91"))
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2 + 0.25, label, ha="center", fontsize=7.5,
                    color="#52645E", bbox=dict(facecolor="#F4F7F6", edgecolor="none", pad=1))

    arrow(2.6, 3.6, 3.2, 3.6, "ECG input")
    arrow(5.4, 3.6, 6.0, 3.6, "REST JSON / multipart")
    arrow(8.2, 3.6, 8.8, 3.6, "window")
    arrow(11.0, 4.25, 11.2, 4.8, "first stage")
    arrow(10.0, 3.0, 11.2, 2.2, "confidence < 0.90")
    arrow(11.2, 5.6, 11.2, 5.6)
    arrow(7.1, 3.0, 7.1, 1.5, "load artifacts")

    ax.text(7.0, 6.48, "Real-Time ECG Anomaly Detection using TinyML",
            ha="center", fontsize=18, fontweight="bold", color="#17352B")
    ax.text(7.0, 6.05,
            "Hybrid architecture: fast edge screening, selective cloud escalation, image digitization and web monitoring",
            ha="center", fontsize=9.5, color="#687681")

    ax.text(8.85, 5.55, "Routing decision", ha="center", fontsize=8.5,
            color="#687681", bbox=dict(facecolor="#FFF1D6", edgecolor="#CDB98F", boxstyle="round,pad=0.25"))
    ax.annotate("", xy=(11.2, 5.45), xytext=(9.95, 4.2),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#177F66",
                                connectionstyle="arc3,rad=-0.15"))

    plt.tight_layout(pad=0.8)
    fig.savefig(HLD_IMAGE, dpi=220, bbox_inches="tight", facecolor="#F4F7F6")
    plt.close(fig)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.keep_with_next = True
    return p


def add_bullets(doc, items):
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def add_numbered(doc, items):
    for item in items:
        doc.add_paragraph(item, style="List Number")


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for i, header in enumerate(headers):
        cell = hdr.cells[i]
        cell.text = header
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_shading(cell, "17352B")
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
    for row_data in rows:
        row = table.add_row()
        for i, value in enumerate(row_data):
            cell = row.cells[i]
            cell.text = str(value)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(8.5)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    doc.add_paragraph()
    return table


def add_callout(doc, title, text):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.cell(0, 0)
    set_cell_shading(cell, "FFF4D6")
    p = cell.paragraphs[0]
    r = p.add_run(title + "  ")
    r.bold = True
    r.font.color.rgb = RGBColor(143, 47, 43)
    p.add_run(text)
    doc.add_paragraph()


create_architecture_image()

doc = Document()
section = doc.sections[0]
section.top_margin = Inches(0.65)
section.bottom_margin = Inches(0.65)
section.left_margin = Inches(0.75)
section.right_margin = Inches(0.75)

styles = doc.styles
styles["Normal"].font.name = "Aptos"
styles["Normal"].font.size = Pt(9.5)
styles["Title"].font.name = "Aptos Display"
styles["Heading 1"].font.name = "Aptos Display"
styles["Heading 1"].font.color.rgb = RGBColor(23, 127, 102)
styles["Heading 2"].font.name = "Aptos Display"
styles["Heading 2"].font.color.rgb = RGBColor(47, 111, 145)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("HIGH-LEVEL AND LOW-LEVEL DESIGN")
r.bold = True
r.font.size = Pt(16)
r.font.color.rgb = RGBColor(23, 127, 102)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Real-Time ECG Anomaly Detection using TinyML")
r.bold = True
r.font.size = Pt(24)
r.font.name = "Aptos Display"

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Hybrid Edge-Cloud ECG Monitoring and Image-Analysis Application\n")
p.add_run("Version 1.0  |  15 December 2026").italic = True

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Prepared from the implementation in the ecg_hybrid_edge_cloud_project workspace")

doc.add_page_break()

add_heading(doc, "1. Document Control", 1)
add_table(doc,
          ["Item", "Description"],
          [["Document title", "HLD and LLD - Real-Time ECG Anomaly Detection using TinyML"],
           ["System status", "Research/educational prototype"],
           ["Primary runtime", "Python 3.12, local HTTP server"],
           ["Document scope", "Architecture, components, interfaces, classes, data flow, APIs, deployment and limitations"],
           ["Owner", "Project team / Engineering documentation"],
           ["Clinical status", "Not a diagnostic or medical-decision system"]],
          [2.0, 5.4])

add_heading(doc, "2. Executive Summary", 1)

doc.add_paragraph(
    "The project implements a hybrid Edge-Cloud framework for ECG anomaly detection. "
    "A lightweight on-device-style model screens every 200-sample ECG window. If the edge "
    "confidence is at least 0.90, the final result is returned locally. Low-confidence beats "
    "are escalated to a heavier cloud-style model. The system also accepts ECG strip images, "
    "digitizes the waveform, segments heartbeats, applies the same hybrid pipeline and produces "
    "an ST-segment-based risk indicator."
)

add_callout(doc, "Clinical Disclaimer:",
            "This system is a synthetic-data-trained educational prototype. It must not be used to diagnose heart attacks or replace clinical ECG interpretation.")

add_heading(doc, "3. Requirements", 1)
add_heading(doc, "3.1 Functional Requirements", 2)
add_table(doc,
          ["ID", "Requirement", "Implementation"],
          [["FR-01", "Generate synthetic normal and anomaly ECG windows", "data_generator.py"],
           ["FR-02", "Extract 10 lightweight features", "features.py"],
           ["FR-03", "Run edge-first classification", "HybridECGPipeline._edge_infer"],
           ["FR-04", "Escalate uncertain beats to cloud model", "confidence threshold 0.90"],
           ["FR-05", "Provide live synthetic streaming", "POST /api/stream"],
           ["FR-06", "Compare hybrid and cloud-only performance", "GET /api/evaluate"],
           ["FR-07", "Upload and analyze ECG strip images", "POST /api/upload"],
           ["FR-08", "Generate an annotated ECG plot", "analyze_image.py"],
           ["FR-09", "Return LOW/MODERATE/HIGH risk indicator", "risk_assessment.py"],
           ["FR-10", "Display metrics and beat-level results in browser", "frontend/index.html"]],
          [0.6, 3.2, 3.6])

add_heading(doc, "3.2 Non-Functional Requirements", 2)
add_table(doc,
          ["Category", "Requirement", "Current realization"],
          [["Latency", "Edge decisions should be near real-time", "Fixed simulated 1.2 ms edge cost"],
           ["Privacy", "Send raw ECG only when necessary", "data_transmitted flag and routing result"],
           ["Scalability", "Support local demonstration workloads", "ThreadingHTTPServer"],
           ["Usability", "Browser-based upload and monitoring", "Static HTML dashboard"],
           ["Portability", "Run on a Python workstation", "Standard HTTP server and local artifacts"],
           ["Maintainability", "Separate signal, model, pipeline, web and UI concerns", "Module-level separation"],
           ["Reliability", "Handle invalid uploads gracefully", "Content and file validation in app.py"],
           ["Security", "Avoid arbitrary uploaded paths", "basename sanitization and fixed upload directory"]],
          [1.1, 3.2, 3.1])

add_heading(doc, "4. High-Level Design", 1)
add_heading(doc, "4.1 System Context", 2)
doc.add_picture(str(HLD_IMAGE), width=Inches(7.1))
last = doc.paragraphs[-1]
last.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_heading(doc, "4.2 Logical Architecture", 2)
add_table(doc,
          ["Layer", "Responsibility", "Key implementation"],
          [["Experience", "User interaction, live stream, upload and result visualization", "frontend/index.html"],
           ["API/Web", "HTTP routing, multipart upload, JSON responses and static file delivery", "app.py"],
           ["Application", "Orchestrates inference, evaluation and image analysis", "hybrid_pipeline.py, analyze_image.py, evaluate.py"],
           ["ML Edge", "10-feature inference with confidence", "LogisticRegression + StandardScaler"],
           ["ML Cloud", "Raw-window second opinion", "RandomForestClassifier, 200 trees"],
           ["Signal Processing", "Synthetic ECG, image trace extraction and beat segmentation", "data_generator.py, image_ecg_reader.py"],
           ["Risk Heuristic", "ST-segment elevation and anomaly combination", "risk_assessment.py"],
           ["Artifacts", "Persistence and generated plots", "models/*.joblib, results/*, uploads/*"]],
          [1.1, 3.4, 2.9])

add_heading(doc, "4.3 End-to-End Hybrid Processing", 2)
add_numbered(doc, [
    "A synthetic beat or uploaded ECG image enters the system.",
    "For an image, Otsu thresholding extracts a 1-D trace and SciPy detects R-peaks; fixed 200-point windows are created around valid peaks.",
    "The edge stage extracts mean, standard deviation, range, peak position, zero crossings, energy and related features.",
    "The edge model predicts the class and confidence.",
    "If confidence is at least 0.90, edge-only routing is returned and raw data is not transmitted.",
    "Otherwise, the raw 200-point window is passed to the cloud-style Random Forest.",
    "The cloud prediction becomes the final verdict and total latency includes simulated edge and network costs.",
    "The ST-segment heuristic computes LOW, MODERATE or HIGH risk and the browser renders the final report.",
])

add_heading(doc, "4.4 Deployment View", 2)
add_bullets(doc, [
    "User workstation: Chrome or another modern browser.",
    "Application host: Windows workstation running the Python HTTP server on 127.0.0.1:5050.",
    "Browser and API communicate over local HTTP.",
    "Joblib model artifacts are loaded from the models directory by HybridECGPipeline.",
    "Generated plots are saved in results and uploaded originals are stored in uploads.",
    "Production deployment would require HTTPS, authentication, persistent storage, real MQTT/HTTPS inference integration and an MCU deployment artifact.",
])

add_heading(doc, "5. Low-Level Design", 1)
add_heading(doc, "5.1 Component: data_generator", 2)
doc.add_paragraph(
    "Window length is 200 samples at 360 Hz, approximately 0.56 seconds. Normal beats combine P, QRS and T Gaussian components with sensor noise and baseline wander. "
    "Anomalies include PVC, ST elevation, motion/artifact and tachycardia. The severity range is 0.35 to 1.0 for anomaly subtypes."
)
add_table(doc,
          ["Output", "Type", "Description"],
          [["X", "numpy float32 array, (n, 200)", "Raw ECG window matrix"],
           ["y", "numpy int array, (n)", "0 = normal, 1 = anomaly"],
           ["meta", "list[dict]", "kind and severity for each window"]],
          [1.5, 2.3, 3.6])

add_heading(doc, "5.2 Component: features", 2)
add_table(doc,
          ["Index", "Feature", "Formula / meaning"],
          [["0", "mean", "w.mean()"], ["1", "std", "w.std()"], ["2", "min", "Minimum amplitude"],
           ["3", "max", "Maximum amplitude"], ["4", "range", "max-min"],
           ["5", "peak_amplitude", "Value at absolute maximum"], ["6", "peak_position_norm", "Peak index / window length"],
           ["7", "zero_crossings", "Sign changes around mean"], ["8", "energy", "mean(w squared)"],
           ["9", "skewness", "Third standardized moment"]],
          [0.6, 1.7, 5.1])

add_heading(doc, "5.3 Component: hybrid_pipeline", 2)
add_table(doc,
          ["Method", "Input", "Output / behavior"],
          [["__init__", "model_dir, confidence_threshold, seed", "Loads edge model, scaler and cloud model"],
           ["_edge_infer", "200-point numpy window", "edge_pred, edge_confidence"],
           ["_cloud_infer", "200-point numpy window", "cloud_pred, cloud_confidence"],
           ["process", "200-point numpy window", "Prediction, route, confidences, latency and transmission flag"],
           ["process_batch", "n x 200 array", "List of process() results"]],
          [1.5, 2.4, 3.5])

add_heading(doc, "5.4 Routing Decision Logic", 2)
p = doc.add_paragraph()
r = p.add_run("Pseudocode\n")
r.bold = True
p.add_run("edge_pred, edge_conf = edge_infer(window)\n"
          "if edge_conf >= 0.90:\n"
          "    return edge result (latency = 1.2 ms, transmit = false)\n"
          "cloud_pred, cloud_conf = cloud_infer(window)\n"
          "latency = 1.2 ms + random(60 ms, 140 ms)\n"
          "return cloud result (transmit = true)")

add_heading(doc, "5.5 Train and Evaluation Design", 2)
add_table(doc,
          ["Stage", "Configuration", "Purpose"],
          [["Dataset", "4,000 synthetic beats, 25% anomalies", "Training/edge-cloud model development"],
           ["Split", "75% train, 25% test, stratified", "Measure held-out performance"],
           ["Edge", "StandardScaler + LogisticRegression", "Light, interpretable feature model"],
           ["Cloud", "RandomForestClassifier, 200 trees, max_depth=12", "Raw 200-point second opinion"],
           ["Evaluation", "1,000 beats, 25% anomalies", "Hybrid versus cloud-only metrics"],
           ["Metrics", "Accuracy, F1, latency, transmission", "Outcome and privacy comparison"]],
          [1.2, 3.2, 3.0])

add_heading(doc, "5.6 Image Processing Design", 2)
add_numbered(doc, [
    "Read PNG/JPG using OpenCV.",
    "Convert to grayscale.",
    "Apply inverse-binary OTSU thresholding.",
    "Select the mean dark trace row for each image column.",
    "Interpolate missing columns and invert vertically.",
    "Normalize trace amplitude to TARGET_STD = 0.215.",
    "Detect R-peaks with scipy.find_peaks.",
    "Create a 200-point window around each valid peak.",
    "Add calibrated Gaussian noise with standard deviation 0.05.",
    "Process each beat through the hybrid pipeline.",
])

add_heading(doc, "5.7 Risk Assessment Design", 2)
add_table(doc,
          ["Input", "Calculation", "Result"],
          [["Anomaly = 1 + ST elevation >= 0.12", "ST segment average minus baseline", "HIGH"],
           ["Anomaly = 1 + no significant elevation", "ST elevation below threshold", "MODERATE"],
           ["Anomaly = 0", "Normal morphology classification", "LOW"]],
          [2.8, 2.8, 1.8])

add_heading(doc, "5.8 REST API and JSON Contracts", 2)
add_table(doc,
          ["Endpoint", "Method", "Purpose", "Success response"],
          [["/", "GET", "Serve dashboard", "text/html"],
           ["/api/samples", "GET", "List built-in sample images", "{samples: []}"],
           ["/api/stream", "POST", "Run synthetic beats", "{beats, transmitted_count, transmitted_percent}"],
           ["/api/evaluate", "GET", "Run 1,000-beat evaluation", "{hybrid, cloud, escalated_count, ...}"],
           ["/api/analyze?image=...", "GET", "Analyze built-in sample", "{image, beats, summary, plot}"],
           ["/api/upload", "POST", "Multipart ECG image upload", "{image, beats, summary, plot}"],
           ["/results/<file>", "GET", "Serve generated plot", "image/png"],
           ["/uploads/<file>", "GET", "Serve uploaded original", "image/png or image/jpeg"]],
          [1.5, 0.6, 2.4, 2.9])

add_heading(doc, "6. Data Model", 1)
add_heading(doc, "6.1 Beat Result", 2)
add_table(doc,
          ["Field", "Type", "Description"],
          [["index", "integer", "Beat index"], ["verdict", "string", "NORMAL or ANOMALY"],
           ["confidence_percent", "float", "Model confidence as a percentage"], ["route", "string", "EDGE or EDGE -> CLOUD"],
           ["latency_ms", "float", "End-to-end simulated latency"], ["risk", "string", "LOW, MODERATE or HIGH"]],
          [1.7, 1.4, 4.3])

add_heading(doc, "6.2 Hybrid Process Result", 2)
add_table(doc,
          ["Field", "Type", "Description"],
          [["final_prediction", "0 or 1", "Final edge or cloud verdict"], ["route", "string", "edge_only or edge_to_cloud"],
           ["edge_prediction", "0 or 1", "Edge-stage class"], ["edge_confidence", "float", "Maximum edge probability"],
           ["cloud_prediction", "0 or 1 or null", "Cloud class if escalated"], ["cloud_confidence", "float or null", "Cloud probability if escalated"],
           ["latency_ms", "float", "Simulated processing latency"], ["data_transmitted", "boolean", "Whether raw data leaves the edge"]],
          [1.7, 1.5, 4.2])

add_heading(doc, "7. Sequence Scenarios", 1)
add_heading(doc, "7.1 Live Synthetic Stream", 2)
add_numbered(doc, [
    "Browser sends POST /api/stream with beat count.",
    "app.py generates 200-point synthetic beats.",
    "Each beat is processed by HybridECGPipeline.",
    "app.py aggregates table rows and transmission percentage.",
    "Browser updates cards, route summary and beat stream table.",
])

add_heading(doc, "7.2 ECG Image Upload", 2)
add_numbered(doc, [
    "Browser uploads multipart image to /api/upload.",
    "app.py validates size/type and stores it with a UUID filename.",
    "analyze_image/analyze() extracts and segments beats.",
    "Each beat is classified, risk-assessed and plotted.",
    "app.py returns summary and beat-level JSON.",
    "Browser displays original image, annotated plot and beat table.",
])

add_heading(doc, "8. Technology Stack", 1)
add_table(doc,
          ["Area", "Technology", "Role"],
          [["Language", "Python", "All backend, ML, signal and plot logic"],
           ["Machine learning", "scikit-learn", "Logistic Regression, Random Forest, metrics"],
           ["Numerical processing", "NumPy", "Waveforms and feature vectors"],
           ["Signal processing", "SciPy find_peaks", "R-peak detection"],
           ["Image processing", "OpenCV", "Grayscale, thresholding and trace extraction"],
           ["Model persistence", "joblib", "Save/load edge, scaler and cloud artifacts"],
           ["Visualization", "Matplotlib", "Comparison and annotated ECG plots"],
           ["Backend", "Python ThreadingHTTPServer", "Local REST-like HTTP server"],
           ["Frontend", "HTML5, CSS3, JavaScript", "Dashboard, upload and interactive visualization"],
           ["Browser 3D effect", "CSS transforms, animations and canvas", "Heart pulse and ECG line effect"],
           ["Runtime", "Windows workstation", "Local prototype execution"]],
          [1.2, 2.3, 3.9])

add_heading(doc, "9. Error Handling and Validation", 1)
add_table(doc,
          ["Condition", "Behavior"],
          [["Image not found", "404 JSON response"], ["Missing image parameter", "400 JSON response"],
           ["Unsupported upload type", "400: only PNG, JPG and JPEG accepted"], ["Upload larger than 10 MB", "400: upload size limit"],
           ["Trace less than 30% of columns", "ValueError requesting higher-contrast/lighter image"],
           ["Trace shorter than 200 samples", "ValueError requesting wider/longer strip"],
           ["No beats detected", "ValueError requesting 2-3 full heartbeats"],
           ["Inference/server exception", "500 JSON response for sample/evaluation endpoints"]],
          [3.1, 4.3])

add_heading(doc, "10. Security and Privacy", 1)
add_bullets(doc, [
    "A basename is used to prevent path traversal for requested sample and result names.",
    "Uploaded files receive randomized filenames.",
    "Only PNG/JPG/JPEG extensions are accepted.",
    "The application binds only to 127.0.0.1 for local use.",
    "Raw ECG transmission is modeled as true only when confidence falls below the edge threshold.",
    "The current prototype has no authentication or encrypted transport and should not process real patient data.",
    "Production readiness requires TLS, identity and access control, audit logs, encrypted storage, retention controls and secure APIs.",
])

add_heading(doc, "11. Performance and Observed Prototype Metrics", 1)
doc.add_paragraph("The following values are representative of the project run and may change because synthetic data and simulated latency include seeded randomness.")
add_table(doc,
          ["Metric", "Hybrid", "Cloud-only"],
          [["Accuracy", "95.6%", "95.8%"], ["F1 score", "0.904", "0.908"],
           ["Average latency", "26.4 ms", "101.4 ms"], ["Raw data transmitted", "25.1%", "100%"]],
          [3.2, 2.0, 2.0])

doc.add_paragraph("Representative outcome: the hybrid implementation retained approximately 99.8% of the reported cloud-only accuracy while reducing average latency and transmitted ECG data.")

add_heading(doc, "12. Deployment and Operations", 1)
add_numbered(doc, [
    "Install dependencies from requirements.txt.",
    "Ensure the models directory contains edge_model.joblib, edge_scaler.joblib and cloud_model.joblib.",
    "Start the dashboard with python app.py.",
    "Open http://127.0.0.1:5050 in a browser.",
    "Run synthetic stream/evaluation or upload an ECG strip for analysis.",
])

add_heading(doc, "13. Testing Strategy", 1)
add_table(doc,
          ["Test area", "Test scenario", "Expected behavior"],
          [["Synthetic stream", "Run 15, 30 or 50 beats", "Beat rows and routing summary populate"],
           ["Evaluation", "Run 1,000-beat evaluation", "Accuracy, F1, latency and transmission metrics populate"],
           ["Image sample", "Analyze normal/PVC/ST elevation sample", "At least one beat and annotated plot are produced"],
           ["Upload", "Upload valid PNG/JPG", "UUID file and analysis response are produced"],
           ["Upload", "Upload wrong type", "400 error returned"],
           ["Upload", "Upload image larger than 10 MB", "400 error returned"],
           ["Image quality", "Upload short/low-contrast image", "Clear validation error"],
           ["Routing", "Force low edge confidence", "Edge -> Cloud route and cloud result"],
           ["Routing", "Force high edge confidence", "Edge-only route and no data transmission"]],
          [1.2, 2.6, 3.6])

add_heading(doc, "14. Risks, Assumptions and Future Work", 1)
add_table(doc,
          ["Topic", "Limitation / recommendation"],
          [["Clinical validity", "Synthetic models and heuristic risk must not be considered diagnostic."],
           ["Real ECG data", "Replace synthetic generator with vetted MIT-BIH/PTB-XL/WFDB datasets."],
           ["TinyML", "Replace simulated edge model with quantized TFLite Micro or emlearn artifact on MCU."],
           ["Cloud", "Replace simulated latency and local joblib call with authenticated HTTPS/MQTT endpoint."],
           ["Image digitization", "Add calibration, lead detection and grid removal for photographs and complex layouts."],
           ["Security", "Add TLS, authentication, authorization, encryption and audit logging."],
           ["Model monitoring", "Add drift, calibration, uncertainty and adversarial image validation."],
           ["Scalability", "Introduce service workers or API gateway and containerized deployment."],
           ["Availability", "Add health checks, replicas, backups and graceful recovery."],
           ["Observability", "Add structured logs, tracing and monitoring dashboards."]],
          [1.8, 5.6])

add_heading(doc, "15. Appendices", 1)
add_heading(doc, "Appendix A - Repository Module Map", 2)
add_table(doc,
          ["File", "Role"],
          [["main.py", "Train, stream and evaluate entry point"], ["app.py", "Local web server and API"],
           ["frontend/index.html", "Browser dashboard"], ["data_generator.py", "Synthetic ECG generator"],
           ["features.py", "10 lightweight edge features"], ["train_models.py", "Model training and artifact export"],
           ["hybrid_pipeline.py", "Routing and inference orchestration"], ["evaluate.py", "Hybrid/cloud baseline evaluation"],
           ["iot_simulator.py", "Text live-stream demonstration"], ["image_ecg_reader.py", "Image trace extraction and segmentation"],
           ["risk_assessment.py", "ST-segment risk heuristic"], ["analyze_image.py", "End-to-end image report and plot"]],
          [2.2, 5.2])

add_heading(doc, "Appendix B - Architecture Summary", 2)
doc.add_paragraph(
    "ECG source -> image or synthetic window -> edge feature extraction / edge model -> confidence router -> "
    "edge-only result or raw-window cloud inference -> final prediction -> ST risk assessment -> browser presentation"
)

add_callout(doc, "Final Note:",
            "This document describes the implemented prototype. It is intended for engineering, academic and demonstration purposes and not for clinical use.")

# Header/footer
for sec in doc.sections:
    header = sec.header.paragraphs[0]
    header.text = "ECG Hybrid Edge-Cloud | HLD and LLD"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in header.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(104, 118, 129)

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Research/Educational Prototype  |  Page ")
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(104, 118, 129)

    fld = footer.add_run()
    fld._r.append(__import__("docx").oxml.OxmlElement("w:fldSimple"))

# Replace the simple footer field node with a page field where supported.
for sec in doc.sections:
    footer = sec.footer.paragraphs[0]
    for run in footer.runs:
        run.font.size = Pt(8)


doc.core_properties.title = "HLD and LLD - Real-Time ECG Anomaly Detection using TinyML"
doc.core_properties.subject = "Hybrid Edge-Cloud ECG Architecture and Detailed Design"
doc.core_properties.author = "Engineering Design Team"
doc.save(DOCX_PATH)
print(DOCX_PATH)
