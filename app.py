from flask import Flask, render_template, request
from pypdf import PdfReader
from pypdf.errors import PdfReadError
import joblib

from text_validator import is_valid_en, is_valid_uk, is_valid_file


app = Flask(__name__)
modelEN = joblib.load("ML/LR_Char/model_raid_15000_grid.joblib")
modelUK = joblib.load("ML/LR_Word/modelUK.joblib")


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    language = request.form.get("language", "uk")
    text = request.form.get("text", "")
    file = request.files.get("file")

    if language == "uk":
        validator, model = is_valid_uk, modelUK
    elif language == "en":
        validator, model = is_valid_en, modelEN
    else:
        return render_template(
            "index.html",
            prediction="Непідтримувана мова / Unsupported language",
            text=text,
        )

    if file is not None and file.filename:
        filename = file.filename.lower()

        if filename.endswith(".txt"):
            valid, result = is_valid_file(file.read(), language)
            if valid:
                text = result

        elif filename.endswith(".pdf"):
            try:
                reader = PdfReader(file.stream)
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            except PdfReadError:
                result = "Не вдалося прочитати PDF-файл" if language == "uk" else "Could not read the PDF file"
                return render_template("index.html", prediction=result, text=text)

            if not text.strip():
                result = "У PDF не знайдено тексту" if language == "uk" else "No text found in the PDF"
                return render_template("index.html", prediction=result)

            valid, result = validator(text)

        else:
            result = "Оберіть файл у форматі .txt або .pdf" if language == "uk" else "Choose a .txt or .pdf file"
            return render_template("index.html", prediction=result, text=text)

        if not valid:
            if result == "0":
                result = f"Прогноз моделі: ШІ | Оцінка моделі: 100%" if language == "uk" else f"Model prediction: AI | Model score: 100%"
            return render_template("index.html", prediction=result, text=text)

    else:
        if not text:
            return render_template("index.html")

        valid, result = validator(text)
        if not valid:
            if result == "0":
                result = f"Прогноз моделі: ШІ | Оцінка моделі: 100%" if language == "uk" else f"Model prediction: AI | Model score: 100%"
            return render_template("index.html", prediction=result, text=text)

    p_human, p_ai = model.predict_proba([text])[0]

    if p_ai > 0.4:
        verdict = "ШІ" if language == "uk" else "AI"
        confidence = p_ai
    else:
        verdict = "людина" if language == "uk" else "human"
        confidence = p_human

    if language == "uk":
        prediction = f"Прогноз моделі: {verdict} | Оцінка моделі: {confidence:.1%}"
    else:
        prediction = f"Model prediction: {verdict} | Model score: {confidence:.1%}"

    return render_template("index.html", prediction=prediction, text=text)