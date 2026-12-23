"""Web interface for the sentiment classifier."""
from pathlib import Path

import gradio as gr
import joblib

from sentiment import clean_text, load_data, prepare, train_and_compare

MODEL_FILE = Path("sentiment_model.joblib")


def get_model():
    # Logistic Regression is used here because it gives probabilities
    if MODEL_FILE.exists():
        model = joblib.load(MODEL_FILE)
        if hasattr(model, "predict_proba"):
            return model
    fitted, _ = train_and_compare(*prepare(load_data()))
    model = fitted["Logistic Regression"]
    joblib.dump(model, MODEL_FILE)
    return model


def judge(model, review):
    """Return (is_positive, confidence), or None if there is no English text."""
    cleaned = clean_text(review or "")
    if not cleaned:
        return None
    positive = float(model.predict_proba([cleaned])[0][1])
    return positive >= 0.5, max(positive, 1 - positive)


def card(is_positive, confidence):
    icon, word, color = (("😊", "Positive", "#15803d") if is_positive
                         else ("😞", "Negative", "#b91c1c"))
    note = ("The model is not very sure. The review may be mixed."
            if confidence < 0.65 else "")
    return f"""<div style="background:{color};border-radius:16px;padding:24px;text-align:center">
<div style="font-size:56px">{icon}</div>
<div style="font-size:30px;font-weight:700;color:white">{word}</div>
<div style="color:white">Confidence: {confidence:.0%}</div>
<div style="background:rgba(255,255,255,.3);border-radius:8px;margin:12px 0">
<div style="background:white;height:10px;border-radius:8px;width:{confidence:.0%}"></div></div>
<div style="color:white">{note}</div></div>"""


def build_app(model):
    def analyze(review):
        result = judge(model, review)
        if result is None:
            raise gr.Error("Please type a review in English first.")
        return card(*result)

    def analyze_many(text):
        rows = []
        for line in (text or "").splitlines():
            result = judge(model, line)
            if result:
                label = "😊 Positive" if result[0] else "😞 Negative"
                rows.append([line.strip(), label, f"{result[1]:.0%}"])
        if not rows:
            raise gr.Error("Please type at least one review.")
        positive = sum(r[1].endswith("Positive") for r in rows)
        summary = f"### {positive} positive, {len(rows) - positive} negative"
        table = gr.Dataframe(value=rows, headers=["Review", "Sentiment", "Confidence"])
        return summary, table

    with gr.Blocks(title="Review Sentiment Analyzer") as demo:
        gr.Markdown("# 🛒 Review Sentiment Analyzer\nFind out if a product review is positive or negative.")
        with gr.Tab("One review"):
            with gr.Row():
                with gr.Column():
                    review = gr.Textbox(lines=6, label="Write or paste a review",
                                        placeholder="Example: The sound quality is great...")
                    with gr.Row():
                        clear = gr.Button("Clear")
                        check = gr.Button("Check sentiment", variant="primary")
                with gr.Column():
                    output = gr.HTML("<p>Your result will appear here.</p>")
            gr.Examples([["Great product, works perfectly!"],
                         ["It stopped working after two days. Waste of money."],
                         ["Nice design, but the battery is disappointing."]],
                        inputs=review, label="Try an example")
            check.click(analyze, review, output)
            review.submit(analyze, review, output)
            clear.click(lambda: ("", "<p>Your result will appear here.</p>"),
                        None, [review, output])
        with gr.Tab("Many reviews"):
            many = gr.Textbox(lines=8, label="One review per line")
            check_all = gr.Button("Check all", variant="primary")
            summary = gr.Markdown()
            table = gr.Dataframe(headers=["Review", "Sentiment", "Confidence"],
                                 interactive=False, wrap=True)
            check_all.click(analyze_many, many, [summary, table])
    return demo


if __name__ == "__main__":
    build_app(get_model()).launch()
