# Decision Tree (ID3) From Scratch in Clojure

## 1. Project Motivation and Initial Idea

The initial goal of this project was to design and implement a clothing recommendation system.
The motivation was to explore how user preferences (such as brand, category, budget, rating, color, and size) can be used to recommend suitable products.

The project was intentionally implemented in Clojure, with a focus on:
* functional programming principles
* data transformation pipelines (data preprocessing, normalization, discretization)
* understanding machine learning algorithms at a low level

No machine learning libraries were used for model training or inference.

---

## 2. Rule-Based Recommendation System

As a first step, a rule-based expert system was implemented.
[Fashion products dataset](https://www.kaggle.com/datasets/bhanupratapbiswas/fashion-products) from Kaggle was used.

* Characteristics:
  * Explicit rules based on domain knowledge:
    * price ≤ budget
    * rating ≥ minimum rating
    * category match
    * brand match
    * size match
    * color match
  * Deterministic and fully interpretable

* Advantages:
  * Predictable behavior
  * Easy to understand
  * Performed well in controlled scenarios

* Limitations:
  * Hard-coded logic
  * No learning capability
  * Not scalable or adaptive

This motivated the transition toward a machine learning–based approach.

---

## 3. Implementing the ID3 Algorithm From Scratch

The main focus of the project became the implementation of the ID3 decision tree algorithm, entirely from scratch. For reference, it was used **J.R. Quinlan (1986) - Induction of Decision Trees**. 
 
Implemented components:
* Entropy calculation
* Information gain (IG)
* Recursive tree construction
* Prediction

Key constraints:
* No ML libraries
* No external decision tree implementations
* Full control over algorithm internals

The goal was not to build the best model, but to fully understand and implement the ID3 algorithm.

---

## 4. Artificial Dataset Generation for Clothing Recommendation

Since no labeled dataset for clothing recommendation was available, a synthetic dataset was generated.

Dataset generation strategy:
* All `(user, product)` pairs were created
* A function simulate-label was used to generate labels:
  * `:recommend`
  * `:not-recommend`

This function encoded rules similar to the rule-based system:
* budget constraint
* minimum rating
* brand/category match
* size match
* color match

This produced datasets with 50 000 rows.

---

## 5. Training ID3 on Artificial Labels – Critical Findings

The ID3 model was trained on this artificially generated dataset.

Evaluation Results:
* Very high accuracy (≈ 95–99%)
* Precision = 0
* Recall = 0
* F1-score = 0

This was a classic case of overfitting.

Why did this happen?
* The output variable `(label)` was deterministically generated
* The same rules used to generate labels were indirectly present in the feature space
* The decision tree perfectly learned the label-generation logic
* The dataset contained extreme class imbalance (`:not-recommend` dominated)

In conclusion, using machine learning on data where labels are artificially generated from known rules does not demonstrate learning — it demonstrates memorization.

---

## 6. Shift in Project

After identifying the limitations of training on artificially generated labels,
the project shifted focus toward evaluating the ID3 algorithm on real and not artificial datasets.

The goal was to:
* build a generic and reusable implementation of the ID3
* validate the correctness of the ID3 implementation
* observe realistic performance behavior
* avoid label memorization
* analyze model different datasets

Three publicly available datasets were selected:
* [Play Tennis](https://www.kaggle.com/datasets/milapgohil/play-tennis-dataset-weather-based-classifier)
* [Car Evaluation](https://www.kaggle.com/datasets/elikplim/car-evaluation-data-set)
* [Loan Approval](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)

These datasets contain real labels that are not deterministically generated
from the input features, making them suitable for proper evaluation.

---

## 7. Generalizing the Preprocessing Pipeline

To support different datasets, a **fully generic dataset preprocessing** was implemented.

Key features:
* Detection of numeric attributes
* Quantile-based discretization into `:low / :medium / :high`
* No hardcoded attribute names
* Configurable label column
* Preservation of categorical attributes

This allowed the same preprocessing to be reused across all datasets.

---

## 8. Making ID3 Fully Generic

The ID3 implementation was refactored to remove dataset-specific assumptions.

The algorithm now:
* Does not assume a fixed label name
* Does not assume binary classification
* Supports binary and multi-class problems
* Handles unseen attribute values by falling back to the **majority class**

The implementation works for any dataset of the form:

```
 {:attribute1 value1
  :attribute2 value2
  ...
  :label class}
```

### Entropy and Information Gain

To validate the correctness of the ID3 implementation, the Play Tennis dataset (6666 instances) was used as a reference example.

Each instance is represented as a Clojure map:

```
{:outlook :sunny
 :temperature :hot
 :humidity :high
 :wind :weak
 :play "No"}
```
The target label is `:play,` with possible values `"Yes"` and `"No"`.

**Entropy** measures the impurity of a dataset with respect to the class label.

```
Entropy(S) = − ∑ pᵢ · log₂(pᵢ)
```

In the Play Tennis dataset:
* 4080 instances = `"Yes"`
* 2586 instances = `"No"`

```
p(Yes) = 4080 / 6666
p(No) = 2586 / 6666
Entropy(S) 
= −p(Yes)·log₂(p(Yes)) − p(No)·log₂(p(No))
= − (4080/6666) · log₂(4080/6666) − (2586/6666) · log₂(2586/6666)
≈ 0.96346
```

Entropy is implemented in `entropy.clj`:

To improve performance during recursive tree construction, entropy values are memoized.
This avoids recomputing entropy for identical subsets.

ID3 selects the splitting attribute using Information Gain (IG).
```
IG(S, A) = Entropy(S) − ∑ (|Sᵥ| / |S|) · Entropy(Sᵥ)
```

**Example: Attribute `:temperature`**

When splitting the dataset by `Temperature`, the subsets are:
- `Hot` 
- `Mild`
- `Cool`

We compute entropy for each subset and take the **weighted average**.

Information gain is computed in `id3.clj`.

The attribute with the highest information gain is selected as the splitting attribute.

The decision tree is built recursively:

1. If all instances have the same label - return a leaf
1. If no attributes remain - return the majority label
1. Otherwise:
* select attribute with highest IG
* split dataset by attribute values
* recursively build subtrees

Prediction traverses the tree using attribute values from the instance.

If a branch does not exist (unseen attribute value), the algorithm falls back to the **majority class of the training set**.

---

## 9. Experimental API

To avoid code duplication and enable controlled experimentation,
the training and evaluation pipeline was extracted into a clean experimental API.

The `run-id3` function executes the full pipeline:
* preprocessing and discretization
* train/test split
* ID3 tree construction
* prediction
* evaluation using standard metrics

Additionally, a separate benchmarking function `bench-id3` was introduced to measure
decision tree construction time using the Criterium function `quick-bench`.

---

## 10. Evaluation Metrics

To validate correctness and learning behavior, 3 standard datasets were selected from Kaggle 
(_Play Tennis, Car Evaluation, Loan Approval_).

Implemented evaluation metrics include:
* Confusion matrix
* Accuracy
* Precision
* Recall
* F1-score

These metrics were used to:
* Detect overfitting
* Compare performance across datasets
* Validate expected algorithm behavior

---

## 11. Testing and Validation

Unit tests were written for:
* dataset loading from CSV and preprocessing
* entropy and ID3 algorithm
* train/test split
* evaluation metrics
* experimental API

---

## 12. Performance Considerations

Although performance optimization was not the primary goal of this project, performance analysis was included.

The focus was on identifying and removing **unnecessary recomputation** during
ID3 tree construction.

### Implemented optimizations

The following improvements were applied to the ID3 implementation:

- **Entropy computation optimized using `reduce-kv`**
- **Entropy memoization** (`entropy-memo`) to avoid repeated entropy calculations on identical subsets
- **`same-label?` rewritten using `every?`**, allowing early termination when labels differ,
  instead of traversing the entire dataset
- **`build-tree` uses `mapv` instead of `map`**, avoiding lazy sequences
- **`split-by-attribute` materializes the dataset** before grouping

### Benchmarking

Execution time was measured **before and after optimizations** using the
**Criterium** library (`quick-bench` and `with-progress-reporting`).

After applying the optimizations, ID3 tree construction became noticeably faster.
This shows that the changes improved performance without affecting correctness or code readability.

---

## 13. Final Outcome

By the end of the project:
*  ID3 was implemented from scratch
*  A generic preprocessing pipeline was developed
*  Multiple real datasets were evaluated
*  Experimental API was introduced

---

## 14. Conclusion

This project evolved from a simple **rule-based clothing recommender system** 
into a **generic and reusable implementation of the ID3 decision tree algorithm**.

The focus was not on achieving perfect accuracy, but on understanding how decision trees
learn from data, how overfitting can occur, and how evaluation results should be
interpreted correctly.

The final result is a clean and well-tested ID3 implementation, supported by experiments
on real datasets and performance benchmarking.