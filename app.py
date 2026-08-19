from flask import Flask, render_template, request, jsonify, Response
import joblib
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import socket
import ipaddress
import re
from datetime import datetime
import uuid

app = Flask(__name__)

# ---------------------------------------------------------
# Load trained ML artifacts
# ---------------------------------------------------------

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


# ---------------------------------------------------------
# Basic text statistics
# ---------------------------------------------------------

def get_text_stats(text):

    words = re.findall(r"\b[\w'-]+\b", text)
    sentences = re.split(r"[.!?]+", text)

    words_count = len(words)
    characters = len(text)

    sentences_count = len(
        [s for s in sentences if s.strip()]
    )

    average_word_length = (
        round(
            sum(len(word) for word in words) / words_count,
            2
        )
        if words_count
        else 0
    )

    uppercase_words = sum(
        1
        for word in words
        if len(word) > 2 and word.isupper()
    )

    exclamation_count = text.count("!")
    question_count = text.count("?")

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    long_words = sum(
        1
        for word in words
        if len(word) >= 8
    )

    return {
        "words": words_count,
        "characters": characters,
        "sentences": sentences_count,
        "average_word_length": average_word_length,
        "uppercase_words": uppercase_words,
        "exclamations": exclamation_count,
        "questions": question_count,
        "paragraphs": len(paragraphs),
        "long_words": long_words
    }


# ---------------------------------------------------------
# Sensational vocabulary
# ---------------------------------------------------------

SENSATIONAL_WORDS = {
    "shocking",
    "breaking",
    "unbelievable",
    "secret",
    "exposed",
    "urgent",
    "destroyed",
    "explosive",
    "scandal",
    "conspiracy",
    "miracle",
    "insane"
}


# ---------------------------------------------------------
# Content / linguistic signals
# ---------------------------------------------------------

def get_content_signals(text):

    words = re.findall(
        r"\b[a-zA-Z]+\b",
        text.lower()
    )

    sensational_matches = [
        word
        for word in words
        if word in SENSATIONAL_WORDS
    ]

    stats = get_text_stats(text)

    signals = []

    # Article length
    if stats["words"] >= 100:
        signals.append({
            "type": "positive",
            "text": "Article contains substantial text"
        })
    else:
        signals.append({
            "type": "neutral",
            "text": "Short content may provide less context"
        })

    # Sensational vocabulary
    if sensational_matches:
        signals.append({
            "type": "warning",
            "text": (
                f"{len(sensational_matches)} "
                "sensational term(s) detected"
            ),
            "details": sensational_matches
        })
    else:
        signals.append({
            "type": "positive",
            "text": "No obvious sensational terms detected"
        })

    # Exclamation marks
    if stats["exclamations"] >= 3:
        signals.append({
            "type": "warning",
            "text": "Frequent exclamation marks detected"
        })
    else:
        signals.append({
            "type": "positive",
            "text": "Normal exclamation-mark usage"
        })

    # Uppercase
    if stats["uppercase_words"] >= 5:
        signals.append({
            "type": "warning",
            "text": "Multiple uppercase words detected"
        })
    else:
        signals.append({
            "type": "positive",
            "text": "No excessive uppercase usage detected"
        })

    # Questions
    if stats["questions"] >= 5:
        signals.append({
            "type": "warning",
            "text": "High number of question marks detected"
        })
    else:
        signals.append({
            "type": "positive",
            "text": "Question-mark usage appears moderate"
        })

    # Long words
    if stats["words"] > 0:

        long_word_ratio = (
            stats["long_words"] /
            stats["words"]
        )

        if long_word_ratio > 0.25:

            signals.append({
                "type": "neutral",
                "text": "Higher proportion of longer words detected"
            })

    return signals


# ---------------------------------------------------------
# Reading complexity
# ---------------------------------------------------------

def get_readability(text):

    stats = get_text_stats(text)

    words = stats["words"]
    sentences = stats["sentences"]

    if words == 0 or sentences == 0:
        return {
            "words_per_sentence": 0,
            "reading_level": "Insufficient text"
        }

    words_per_sentence = round(
        words / sentences,
        1
    )

    if words_per_sentence < 12:
        level = "Easy to read"
    elif words_per_sentence < 20:
        level = "Moderate"
    else:
        level = "Complex"

    return {
        "words_per_sentence": words_per_sentence,
        "reading_level": level
    }


# ---------------------------------------------------------
# Explainable ML prediction
# ---------------------------------------------------------

def analyze_text(text):

    started_at = datetime.now()

    text_vector = vectorizer.transform([text])

    prediction = int(
        model.predict(text_vector)[0]
    )

    probabilities = model.predict_proba(
        text_vector
    )[0]

    confidence = round(
        float(max(probabilities)) * 100,
        2
    )

    if prediction == 1:
        label = "REAL NEWS"
    else:
        label = "FAKE NEWS"

    # -----------------------------------------------------
    # Feature contribution analysis
    # -----------------------------------------------------

    feature_names = (
        vectorizer
        .get_feature_names_out()
    )

    coefficients = model.coef_[0]

    row = text_vector.toarray()[0]

    contributions = []

    for index, value in enumerate(row):

        if value != 0:

            contribution = (
                value *
                coefficients[index]
            )

            contributions.append({
                "word": feature_names[index],
                "score": round(
                    float(contribution),
                    5
                )
            })

    positive_features = sorted(
        [
            x
            for x in contributions
            if x["score"] > 0
        ],
        key=lambda x: x["score"],
        reverse=True
    )[:8]

    negative_features = sorted(
        [
            x
            for x in contributions
            if x["score"] < 0
        ],
        key=lambda x: x["score"]
    )[:8]

    # -----------------------------------------------------
    # Most influential regardless of direction
    # -----------------------------------------------------

    influential_features = sorted(
        contributions,
        key=lambda x: abs(x["score"]),
        reverse=True
    )[:12]

    # -----------------------------------------------------
    # Highlight words found in article
    # -----------------------------------------------------

    text_lower = text.lower()

    highlighted_terms = []

    for feature in influential_features:

        word = feature["word"]

        if word.lower() in text_lower:

            highlighted_terms.append({
                "word": word,
                "score": feature["score"]
            })

    # -----------------------------------------------------
    # Supporting analysis
    # -----------------------------------------------------

    stats = get_text_stats(text)

    signals = get_content_signals(text)

    readability = get_readability(text)

    completed_at = datetime.now()

    processing_time = round(
        (
            completed_at -
            started_at
        ).total_seconds() * 1000,
        2
    )

    # -----------------------------------------------------
    # Investigation timeline
    # -----------------------------------------------------

    timeline = [

        {
            "step": 1,
            "title": "Article received",
            "description":
                "Input text successfully received."
        },

        {
            "step": 2,
            "title": "Text preprocessing",
            "description":
                "Text prepared for machine-learning analysis."
        },

        {
            "step": 3,
            "title": "TF-IDF vectorization",
            "description":
                "Text converted into numerical feature vectors."
        },

        {
            "step": 4,
            "title": "Model classification",
            "description":
                "Logistic Regression evaluated the article."
        },

        {
            "step": 5,
            "title": "Confidence calculation",
            "description":
                "Prediction probability calculated."
        },

        {
            "step": 6,
            "title": "Signal extraction",
            "description":
                "Linguistic patterns and article statistics analyzed."
        },

        {
            "step": 7,
            "title": "Investigation generated",
            "description":
                "Final explainable analysis prepared."
        }

    ]

    # -----------------------------------------------------
    # Investigation metadata
    # -----------------------------------------------------

    report_id = (
        "TL-" +
        datetime.now().strftime("%Y%m%d") +
        "-" +
        uuid.uuid4().hex[:6].upper()
    )

    return {

        "report_id": report_id,

        "prediction": label,

        "prediction_class": prediction,

        "confidence": confidence,

        "probabilities": {
            "class_0": round(
                float(probabilities[0]) * 100,
                2
            ),
            "class_1": round(
                float(probabilities[1]) * 100,
                2
            )
        },

        "stats": stats,

        "readability": readability,

        "signals": signals,

        "positive_features":
            positive_features,

        "negative_features":
            negative_features,

        "influential_features":
            influential_features,

        "highlighted_terms":
            highlighted_terms,

        "timeline":
            timeline,

        "processing_time_ms":
            processing_time,

        "generated_at":
            completed_at.strftime(
                "%d %b %Y, %I:%M:%S %p"
            ),

        "responsible_ai":
            (
                "TruthLens identifies linguistic patterns "
                "learned from its training dataset. "
                "The system does not independently verify "
                "the factual accuracy of individual claims."
            )
    }


# ---------------------------------------------------------
# URL validation
# ---------------------------------------------------------

def is_safe_url(url):

    try:

        parsed = urlparse(url)

        if parsed.scheme not in {
            "http",
            "https"
        }:
            return False

        if not parsed.hostname:
            return False

        hostname = parsed.hostname

        if hostname.lower() in {
            "localhost",
            "localhost.localdomain"
        }:
            return False

        ip = socket.gethostbyname(
            hostname
        )

        ip_obj = ipaddress.ip_address(ip)

        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
        ):
            return False

        return True

    except Exception:

        return False


# ---------------------------------------------------------
# Extract article text
# ---------------------------------------------------------

def extract_article_from_url(url):

    if not is_safe_url(url):

        raise ValueError(
            "This URL is not allowed."
        )

    headers = {

        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/120 Safari/537.36"
        )

    }

    response = requests.get(

        url,

        headers=headers,

        timeout=10,

        allow_redirects=True

    )

    response.raise_for_status()

    if len(response.content) > 5_000_000:

        raise ValueError(
            "The webpage is too large to process."
        )

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    for element in soup([

        "script",
        "style",
        "noscript",
        "nav",
        "footer",
        "header",
        "aside"

    ]):

        element.decompose()

    title = ""

    if soup.title:

        title = soup.title.get_text(
            " ",
            strip=True
        )

    article = soup.find("article")

    if article:

        paragraphs = article.find_all("p")

    else:

        paragraphs = soup.find_all("p")

    text = " ".join(

        p.get_text(
            " ",
            strip=True
        )

        for p in paragraphs

    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    text = text[:20_000]

    if len(text) < 100:

        raise ValueError(
            "Could not extract enough article "
            "text from this webpage."
        )

    return title, text


# ---------------------------------------------------------
# Main page
# ---------------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    result = None

    submitted_text = ""

    if request.method == "POST":

        submitted_text = (
            request.form
            .get("news", "")
            .strip()
        )

        if submitted_text:

            result = analyze_text(
                submitted_text
            )

    return render_template(

        "index.html",

        result=result,

        submitted_text=submitted_text

    )


# ---------------------------------------------------------
# URL analysis API
# ---------------------------------------------------------

@app.route(
    "/analyze-url",
    methods=["POST"]
)
def analyze_url():

    data = request.get_json()

    if not data or not data.get("url"):

        return jsonify({

            "error":
                "Please provide a URL."

        }), 400

    url = data["url"].strip()

    try:

        title, text = (
            extract_article_from_url(url)
        )

        result = analyze_text(text)

        result["title"] = title

        result["url"] = url

        result["extracted_text"] = text

        return jsonify(result)

    except Exception as error:

        return jsonify({

            "error":
                str(error)

        }), 400


# ---------------------------------------------------------
# Download investigation report
# ---------------------------------------------------------

@app.route(
    "/download-report",
    methods=["POST"]
)
def download_report():

    data = request.get_json()

    if not data:

        return jsonify({
            "error":
                "No report data provided."
        }), 400

    prediction = data.get(
        "prediction",
        "UNKNOWN"
    )

    confidence = data.get(
        "confidence",
        0
    )

    report_id = data.get(
        "report_id",
        "UNKNOWN"
    )

    stats = data.get(
        "stats",
        {}
    )

    readability = data.get(
        "readability",
        {}
    )

    signals = data.get(
        "signals",
        []
    )

    features = data.get(
        "influential_features",
        []
    )

    generated_at = data.get(
        "generated_at",
        datetime.now().strftime(
            "%d %b %Y, %I:%M:%S %p"
        )
    )

    # -----------------------------------------------------
    # Build report
    # -----------------------------------------------------

    lines = [

        "==================================================",

        "                 TRUTHLENS",

        "          AI INVESTIGATION REPORT",

        "==================================================",

        "",

        f"Report ID: {report_id}",

        f"Generated: {generated_at}",

        "",

        "--------------------------------------------------",

        "VERDICT",

        "--------------------------------------------------",

        f"Prediction : {prediction}",

        f"Confidence : {confidence}%",

        "",

        "--------------------------------------------------",

        "ARTICLE PROFILE",

        "--------------------------------------------------",

        f"Words              : {stats.get('words', 0)}",

        f"Characters         : {stats.get('characters', 0)}",

        f"Sentences          : {stats.get('sentences', 0)}",

        f"Average word size : "
        f"{stats.get('average_word_length', 0)}",

        f"Paragraphs         : "
        f"{stats.get('paragraphs', 0)}",

        "",

        "--------------------------------------------------",

        "READABILITY",

        "--------------------------------------------------",

        f"Words / sentence : "
        f"{readability.get('words_per_sentence', 0)}",

        f"Reading profile  : "
        f"{readability.get('reading_level', 'Unknown')}",

        "",

        "--------------------------------------------------",

        "CONTENT SIGNALS",

        "--------------------------------------------------",

    ]

    for signal in signals:

        lines.append(

            f"[{signal.get('type', 'info').upper()}] "
            f"{signal.get('text', '')}"

        )

    lines.extend([

        "",

        "--------------------------------------------------",

        "MODEL-INFLUENTIAL FEATURES",

        "--------------------------------------------------",

    ])

    for feature in features:

        lines.append(

            f"{feature.get('word', '')} "
            f"(score: {feature.get('score', 0)})"

        )

    lines.extend([

        "",

        "--------------------------------------------------",

        "RESPONSIBLE AI NOTICE",

        "--------------------------------------------------",

        "TruthLens identifies linguistic patterns learned",

        "from its training dataset. It does not independently",

        "verify the factual accuracy of individual claims.",

        "",

        "==================================================",

        "                 END OF REPORT",

        "=================================================="

    ])

    report = "\n".join(lines)

    filename = (
        f"TruthLens_{report_id}.txt"
    )

    return Response(

        report,

        mimetype="text/plain",

        headers={

            "Content-Disposition":
                f"attachment; filename={filename}"

        }

    )


# ---------------------------------------------------------
# Run application
# ---------------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True
    )