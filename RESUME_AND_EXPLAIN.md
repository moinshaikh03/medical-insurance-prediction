# Resume bullets (apne actual numbers daalna, project.py ke output se)

**Medical Insurance Cost Prediction** | Python, pandas, scikit-learn, Streamlit
- Analysed 1,338 insurance records; found smokers pay ~4x more (~$32K vs ~$8.4K) and that smoking, BMI and age are the top cost drivers.
- Compared Linear Regression and Random Forest; Random Forest reached R2 0.88 with ~$2.5K average error on unseen data.
- Built a Streamlit app that estimates a person's yearly insurance cost from their details.

# 30 second interview answer
"Maine insurance dataset pe regression model banaya jo kharcha predict karta hai. EDA mein dikha ki smoking sabse bada factor hai. Maine Linear Regression aur Random Forest compare kiye, Random Forest ka error aadha tha, to usse chuna. Last mein ek Streamlit app banaya."

# Concepts jo aana chahiye
- **Regression:** jab answer ek number ho (kharcha), category nahi.
- **Train/test split:** 80% data se seekhna, 20% pe test karna, taaki pata chale model naye data pe kaisa hai.
- **One-hot encoding (get_dummies):** text ko 0/1 numbers mein badalna.
- **R2:** model kitna variation samjha paaya (0 se 1).
- **MAE (avg error):** average kitni galti.
- **Random Forest:** bahut saare decision trees ka vote.
- **Feature importance:** kaunsi cheez prediction pe sabse zyada asar daalti hai.
