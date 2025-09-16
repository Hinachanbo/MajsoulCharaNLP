import json
from sentence_transformers import SentenceTransformer, util
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np
from joblib import dump, load

# モデルロード
model = SentenceTransformer("cl-tohoku/bert-base-japanese")

"""
# JSONファイルの読み込み
with open("chara_lines.json", "r", encoding="utf-8") as f:
    data = json.load(f)



X,y = [],[]
for name, lines in data.items():
    emb = model.encode(lines)
    X.extend(emb)
    y.extend([name] * len(lines))

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,stratify=y)
clf = LogisticRegression(max_iter=2000)
clf.fit(X_train, y_train)

# 学習後の clf を保存
dump(clf, "chara_clf.joblib")
"""

# 後でロードして再利用
clf_loaded = load("chara_clf.joblib")

test_line = "今日のお弁当はサンドイッチにしてみました～！二人で食べると、よりおいしく感じるね～"
test_emb = model.encode([test_line])
proba = clf_loaded.predict_proba(test_emb)[0]

char_names = clf_loaded.classes_
score_dict = {name: float(p) for name, p in zip(char_names, proba)}

print(test_line)
print("スコア")
for name, score in score_dict.items():
    print(f"{name}\t{score:.1%}")
print("判定キャラ:", max(score_dict, key=score_dict.get))



"""
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

def predict_character(text):
    emb = model.encode(text,convert_to_tensor=True)
    sims = {name: util.cos_sim(emb,center).item()
            for name,center in char_centers.items()}
    pred = max(sims,key=sims.get)
    return pred,sims

# キャラベクトル化
char_centers = {}
for name, lines in data.items():
    emb = model.encode(lines, convert_to_tensor=True)
    char_centers[name] = emb.mean(dim=0, keepdim=True)

# 判定したい文章
test_line = "俺は魂天神社にお願いする方がまだ確実だと思うワン。"
pred, sims = predict_character(test_line)

# 類似度計算
print(test_line)
print("判定:", pred)
print("各キャラとの類似度:", sims)
"""