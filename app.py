from flask import Flask, request, jsonify, render_template
import json
import random
from joblib import load
from sentence_transformers import SentenceTransformer
from flask_cors import CORS

clf = load("chara_clf.joblib")
model = SentenceTransformer("cl-tohoku/bert-base-japanese")
char_names = clf.classes_

with open("chara_lines.json", "r", encoding="utf-8") as f:
    chara_data = json.load(f)

app = Flask(__name__)
CORS(app)

@app.route("/")
def index():
    return render_template("index.html")  # templates/index.html を返す

@app.route("/predict",methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text","")

    emb = model.encode([text])
    proba = clf.predict_proba(emb)[0]

    score_dict = {name: float(p) for name,p in zip(char_names,proba)}

    result = {
        "text": text,
        "scores": {name: f"{p:.1%}" for name,p in score_dict.items()},
        "predicted": max(score_dict,key=score_dict.get)
    }
    return jsonify(result)

@app.route("/random", methods=["GET"])
def random_line():
    char = random.choice(list(chara_data.keys()))
    other_chars = [c for c in chara_data.keys() if c != char]
    other_lines = [line for c in other_chars for line in chara_data[c]]
    line = random.choice(other_lines)
    return jsonify({"character": char, "line": line})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000,debug=True)