# Parkinsons – ML App (Pro, Tabs v4)

UI מחודש ונעים: לשוניות, Leaderboard, שמירה של המודל הטוב ביותר, טפסי פרדיקציה נוחים, ו־auto-create לדאטה.

## ריצה
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## לשוניות
1. **Data & EDA** – טעינת הדאטה, סטטיסטיקות, קורלציות, התפלגויות.
2. **Results & Compare** – אימון מודל יחיד (עם פרמטרים), או השוואה בין מספר מודלים; Leaderboard; כפתור לשמירת המודל הטוב ביותר כ־Production; גרפים לכל מודל שאומן.
3. **Predict** – פרדיקציה עם המודל הטוב ביותר על הדאטה הקיים, העלאת CSV ל־Batch, וטופס לערך בודד.
4. **Train New** – העלאת דאטה חדש, אימון עליו, והשוואה מול המודל הנוכחי; אם טוב יותר ניתן לקדם אותו.

## תיקיות/קבצים
- `config.py` – קונפיגורציה, רשימת פיצ'רים וגרידי טיוב.
- `model_pipeline.py` – אימון/השוואה/קידום/חיזוי + שמירת גרפים וארטיפקטים עם תגית (artifact_tag).
- `streamlit_app.py` – האפליקציה המעוצבת עם Tabs.
- `.streamlit/config.toml` – ערכת צבעים/טיפוגרפיה.
- `assets/` – גרפים ו־best_model.json.
- `models/` – קנדידטים ו־production.
- `data/parkinsons.csv` – דאטה מוכלל (ייווצר אוטומטית אם חסר).
