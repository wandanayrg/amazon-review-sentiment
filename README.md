# Amazon Product Review Sentiment Analysis

Classifies Amazon product reviews as **positive** or **negative**.

## Workflow
1. Load a balanced sample of 40,000 reviews from the `fancyzhx/amazon_polarity` dataset
2. Clean the text (negations are kept) and split 80/20
3. Convert text to TF-IDF features (unigrams and bigrams), fitted on training data only
4. Compare Logistic Regression, Naive Bayes and Linear SVM
5. Evaluate with accuracy, F1-score, a confusion matrix and error analysis

## Run
**Google Colab:** upload `Amazon_Review_Sentiment.ipynb` and choose *Runtime > Run all*.

**Local:**
```bash
pip install -r requirements.txt
python sentiment.py
```
The first run downloads the dataset, which can take a few minutes.

## Web app
```bash
python app.py
```
Open the local address shown, type a review and press **Check sentiment**. The **Many reviews** tab checks one review per line.

## Results
| Model | Accuracy | F1-score |
|---|---|---|
| Logistic Regression | _add after running_ | _add_ |
| Naive Bayes | _add after running_ | _add_ |
| Linear SVM | _add after running_ | _add_ |

## Limitations
Only two classes (no neutral), English only, and sarcasm or mixed reviews may be misclassified.

## Tools
Python, Google Colab, Pandas, NumPy, Scikit-learn
