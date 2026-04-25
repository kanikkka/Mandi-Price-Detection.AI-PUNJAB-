# 🌾 PunjabiMandi.AI
## Deep Learning Mandi Price Forecaster for Punjab Farmers

---

## Project Kya Hai?

Punjab ke kisano ke liye ek AI system jo **7-14 din pehle** mandi price predict karta hai.
Kisan ko batata hai — **"Aaj becho ya ruko"** aur **"Kaunsi mandi best hai"**.

---

## Novel Features (Kisi Paper Mein Nahi!)

| Feature | Kya Hai |
|---------|---------|
| NASA Parali Data | Satellite se parali burning — transport impact |
| Cold Storage Occupancy | Punjab ke cold storages ki real-time occupancy |
| Multi-Mandi Comparator | 5 mandis compare — transport cost ke saath |
| Punjabi Language UI | Kisan ki apni bhasha mein advice |
| Festival + MSP Calendar | Diwali, Lohri, MSP ka price impact |

---

## Setup Karo

### 1. Dependencies Install Karo
```bash
pip install -r requirements.txt
```

### 2. API Keys Setup Karo
```bash
cp .env.example .env
# .env file mein apni API keys daalo
```

### 3. Poora Pipeline Run Karo
```bash
python run.py
```

### 4. Dashboard Chalao
```bash
streamlit run app.py
```

---

## Project Structure

```
PunjabiMandi_AI/
├── app.py                          # Streamlit Dashboard
├── run.py                          # Main pipeline runner
├── requirements.txt                # Dependencies
├── .env.example                    # API keys template
├── data/
│   ├── raw/                        # Raw collected data
│   └── processed/                  # Processed features
├── models/                         # Trained models saved here
├── src/
│   ├── data_collection/
│   │   ├── agmarknet_scraper.py    # Mandi price data
│   │   └── external_data.py       # Weather + NASA + Cold Storage
│   ├── preprocessing/
│   │   └── preprocessor.py        # Feature engineering
│   ├── model/
│   │   └── lstm_model.py          # LSTM + Attention model
│   └── recommendation/
│       └── recommendation.py      # Becho/Ruko advice engine
└── notebooks/                      # Jupyter notebooks (EDA)
```

---

## Free API Keys Kahan Se Lo

| API | Link | Cost |
|-----|------|------|
| OpenWeatherMap | openweathermap.org/api | FREE |
| NASA FIRMS | firms.modaps.eosdis.nasa.gov | FREE |
| Agmarknet | agmarknet.gov.in | FREE (scraping) |

---

## Tech Stack

- **Deep Learning**: TensorFlow + Keras (LSTM + Attention)
- **Data**: Pandas, NumPy, Scikit-learn
- **Dashboard**: Streamlit + Plotly
- **Backend**: FastAPI
- **Database**: PostgreSQL

---

## Expected Results

| Metric | Target |
|--------|--------|
| MAPE | < 5% |
| Direction Accuracy | > 75% |
| Extra Kamai per Kisan | Rs. 5,000+ |

---

## Research Paper

**Title**: "A Transformer-LSTM Hybrid Framework for Multi-Mandi Agricultural 
Price Forecasting in Punjab with Farmer Decision Support"

**Target Journals**: Scientific Reports, Computers & Electronics in Agriculture

---

*Built for Punjab's Farmers | Total Cost: Rs. 0*
