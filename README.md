
# 📩 Spam Message Classifier using Machine Learning  

## 🧾 Project Overview  
This project is an end-to-end **SMS spam detection system** built using **Python, scikit-learn, and Streamlit**.  
It classifies text messages as either **“Spam”** or **“Ham (Not Spam)”** based on linguistic and statistical patterns.  

The model is trained on the **UCI SMS Spam Collection dataset**, cleaned and optimized to recognize not only promotional spam (like *“Win a free iPhone!”*) but also phishing-style threats (like *“Verify your account now!”*).  

---

## 🧠 Key Features
✅ Text cleaning and preprocessing using NLTK  
✅ TF-IDF vectorization with **bigrams** for better phrase recognition  
✅ Balanced dataset to avoid bias toward non-spam messages  
✅ Trained using **Logistic Regression** for high precision and recall  
✅ Dynamic confidence scores for predictions  
✅ Deployable **Streamlit front-end** for real-time message testing  

---

## ⚙️ Tech Stack
| Category | Tools / Libraries |
|-----------|------------------|
| Language | Python |
| Data Handling | pandas, numpy |
| Visualization | matplotlib, seaborn |
| NLP | nltk, re |
| Model | scikit-learn (Logistic Regression, TF-IDF) |
| Deployment | Streamlit |
| Export | joblib |

---

## 🧩 Model Workflow

1. **Data Preprocessing**  
   - Lowercasing text  
   - Removing special characters (except $, %, £, etc.)  
   - Removing English stopwords  

2. **Handling Imbalance**  
   - Upsampling spam messages to ensure fair training  

3. **Feature Extraction**  
   - TF-IDF Vectorization with bigrams (`ngram_range=(1,2)`)  

4. **Model Training**  
   - Logistic Regression with `class_weight` tuning  
   - Custom threshold adjustment for better spam sensitivity  

5. **Evaluation**  
   - Classification report (Precision, Recall, F1)  
   - Confusion matrix visualization using Seaborn  

---

## 🚀 Results
| Message | Predicted | Confidence |
|----------|------------|-------------|
| “Congratulations! You've won a free iPhone!” | **SPAM** | 80.6% |
| “Are we meeting at 2 pm?” | **HAM** | 78.7% |
| “Your account has been suspended. Verify now!” | **SPAM** | 59.3% |
| “Exclusive offer just for you — claim your $500 gift card!” | **SPAM** | 86.1% |
| “Let's catch up tomorrow.” | **HAM** | 68.0% |

**Accuracy:** ~96%  
**Spam Recall:** Significantly improved through dataset balancing and threshold tuning  

---

## 🖥️ How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/spam-classifier.git
cd spam-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook (optional)
Open `spam_classifier.ipynb` in **Jupyter Notebook** or **VS Code** and execute cells to train and visualize the model.  

### 4. Launch Streamlit app
```bash
streamlit run app.py
```

Then open the URL (usually `http://localhost:8501`) to test messages interactively.  

---

## 📸 Example Outputs
- Confusion matrix visualization  
- Sample predictions with confidence  
- Streamlit demo screenshot  

---

## 📦 Model Files
| File | Description |
|------|--------------|
| `spam_model.pkl` | Trained Logistic Regression model |
| `tfidf_vectorizer.pkl` | Saved TF-IDF vectorizer |
| `app.py` | Streamlit app file |
| `spam_classifier.ipynb` | Jupyter notebook |
| `README.md` | Project documentation |

---

## 💡 Future Improvements
- Integrate deep learning (e.g., LSTM or BERT for text classification)  
- Deploy via Docker or Azure ML  
- Add language detection and multilingual support  

---

## 👤 Author
**Your Name**  
📧 your.email@example.com  
💼 [LinkedIn Profile](https://www.linkedin.com/in/your-link)  
🌐 [Portfolio / GitHub](https://github.com/your-username)
