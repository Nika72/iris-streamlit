# 🌸 Iris Species Classifier

A Machine Learning web application that identifies Iris flower species based on their measurements.

## What Does This App Do?

This app uses Machine Learning to identify which of **3 types of Iris flowers** you have:
- 🌸 **Setosa** - Has small petals
- 🌺 **Versicolor** - Has medium-sized petals  
- 🌼 **Virginica** - Has large petals

## Understanding the Measurements

### What are Sepals and Petals?

An Iris flower has two types of parts:

**🌿 Sepals** (the outer green leaf-like parts):
- These are the protective leaves that cover the flower bud
- Usually green, but can be colorful in Iris flowers
- Located on the outside of the flower

**🌸 Petals** (the inner colorful parts):
- These are the beautiful colored parts of the flower
- Located in the center of the flower
- Usually more delicate than sepals

### Why Measure Both Length AND Width?

Each part has 2 dimensions:
- **Length** = How long it is (from base to tip)
- **Width** = How wide it is (across the middle)

Both measurements help identify the species more accurately!

**Example:**
Imagine measuring a leaf:
- Length: 10 cm (from stem to tip)
- Width: 3 cm (across the widest part)

Same concept applies to flower parts! 📏

## Understanding "Prediction Confidence"

When you click "Predict Species", the app shows:

1. **Main Prediction**: The species the model thinks it is (e.g., "Versicolor")

2. **Prediction Confidence**: Three percentage bars showing how confident the model is for EACH species:
   - Setosa: 48.50%
   - Versicolor: 51.00%
   - Virginica: 0.50%

### What Do These Percentages Mean?

The model doesn't just give ONE answer - it calculates the probability for ALL three species and picks the highest one.

**In your screenshot example:**
- The model is 51% confident it's Versicolor (WINNER ✓)
- The model is 48.5% confident it's Setosa
- The model is only 0.5% confident it's Virginica

**This means:** The flower measurements are very close to both Setosa and Versicolor, but slightly more like Versicolor, so that's the prediction!

### Why Show All Three?

- **High confidence** (>90%): The model is very sure
- **Close percentages** (like 51% vs 48%): The flower is borderline between species
- **Low confidence** (<50% for winner): The measurements might be unusual

## How to Use the App

### Running the App

```bash
# Activate virtual environment
.venv\Scripts\activate

# Run the app
python -m streamlit run app/app.py
```

The app will open at http://localhost:8501

### Measuring Your Flower

1. **Find the Sepals** (outer green/colored parts)
   - Measure the longest one from base to tip = Length
   - Measure across the widest part = Width

2. **Find the Petals** (inner colorful parts)
   - Measure the longest one from base to tip = Length
   - Measure across the widest part = Width

3. **Use centimeters (cm)** for measurements
   - 1 inch = 2.54 cm
   - Use a ruler or measuring tape

### Example Measurements

**Don't have a flower?** Try these examples:

**Setosa (small flower):**
- Sepal: 5.1 cm × 3.5 cm
- Petal: 1.4 cm × 0.2 cm

**Versicolor (medium flower):**
- Sepal: 6.0 cm × 2.7 cm
- Petal: 4.5 cm × 1.5 cm

**Virginica (large flower):**
- Sepal: 6.5 cm × 3.0 cm
- Petal: 5.5 cm × 2.0 cm

## How Accurate Is This?

This Machine Learning model was trained on 150 real Iris flower measurements.

**Accuracy**: The model correctly identifies the species about **97%** of the time!

**How it works:**
1. Scientists measured 150 Iris flowers (50 of each species)
2. The computer learned patterns from these measurements
3. Now it can predict new flowers based on what it learned

**The 3 Species:**
- **Setosa**: Small petals (1-2 cm long), easy to identify
- **Versicolor**: Medium petals (3-5 cm long), sometimes confused with Virginica
- **Virginica**: Large petals (4-7 cm long), the biggest of the three

## Project Structure

```
iris-classifier/
├── app/
│   ├── train_model.py    # Trains the ML model
│   ├── model.joblib      # Saved trained model
│   ├── predict.py        # Prediction functions
│   └── app.py           # Streamlit web interface
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Technologies Used

- **Python** - Programming language
- **scikit-learn** - Machine Learning library
- **Streamlit** - Web framework (pure Python, no JavaScript!)
- **joblib** - Model persistence

## Training the Model

To retrain the model:

```bash
python app/train_model.py
```

This will:
1. Load the Iris dataset
2. Train a Random Forest classifier
3. Print the accuracy score
4. Save the model to `app/model.joblib`

---

Built with  using Streamlit and scikit-learn