# Decision Tree (ID3) From Scratch in Clojure

## 1. Project Motivation and Initial Idea

The initial goal of this project was to design and implement a clothing recommendation system.
The motivation was to explore how user preferences (such as brand, category, budget, rating, color, and size) can be used to recommend suitable products.

The project was intentionally implemented in Clojure, with a focus on:
* functional programming principles
* data transformation pipelines (data preprocessing, normalization, discretization)
* understanding machine learning algorithms at a low level

No machine learning libraries were used for model training or inference.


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