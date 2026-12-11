# 🏥 Medical Insurance Cost Prediction

**Problem:** Insurance company ko pata hona chahiye ki kisi insan ka yearly medical kharcha kitna aayega.
Maine age, BMI, smoking wagairah dekhkar kharcha predict karne wala model banaya.

**Dataset:** 1,338 logon ka data (age, sex, BMI, children, smoker, region, charges). Koi missing value nahi.

## Key findings
- Smokers ka average kharcha **~$32,000**, non-smokers ka **~$8,400** (lagbhag 4 guna).
- Sabse bade factors: **smoking > BMI > age**.
- Random Forest ne Linear Regression ko hara diya (neeche table).

## Model results (20% test data par)
| Model | R2 score | Avg error |
|---|---|---|
| Linear Regression | 0.78 | ~$4,180 |
| Random Forest | 0.88 | ~$2,490 |

(R2 jitna 1 ke paas, utna accha. Avg error = prediction asli kharche se average kitna door hai.)

## Run kaise karein
```
pip install -r requirements.txt
python project.py        # analysis + charts + model comparison
streamlit run app.py     # app
```

## Files
- `project.py`: poora analysis (data load, charts, 2 models, comparison)
- `app.py`: Streamlit app jisme details daalke kharcha predict hota hai
- `insurance.csv`: dataset
- `charts/`: saare charts

## Limitations
- Dataset chhota hai aur US ka hai.
- Sirf 2 models try kiye. Aage XGBoost ya hyperparameter tuning try kar sakte hain.
