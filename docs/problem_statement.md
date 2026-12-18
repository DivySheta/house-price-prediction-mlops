# Problem Statement: House Price Prediction (Ames Housing)

## 1. Background
The Ames Housing dataset was compiled by Professor Dean De Cock (2011) from
the Ames, Iowa Assessor's Office. It records residential property sales in
Ames, Iowa between 2006 and 2010.

- Rows: ~2,930 house sales
- Columns: 82 (80 descriptive features + 2 ID columns, `Order` and `PID`)
- Feature types: a mix of numerical (e.g. living area, year built) and
  categorical (e.g. neighborhood, building type, quality ratings)

It was created as a modern, richer alternative to the classic Boston Housing
dataset.

## 2. Business Problem
A real-estate platform wants to show an **automatic price estimate** for
houses listed on its website.

- **Sellers** get a fair starting price, so they don't underprice or overprice.
- **Buyers** can quickly judge whether a listing is reasonably priced.
- **The platform** saves time compared with manual valuation by agents.

The goal is to estimate a house's sale price from its characteristics
(size, quality, location, age, etc.) accurately enough to be useful as a
first estimate.

## 3. Machine Learning Problem
- **Type:** Supervised learning, **regression**, because the target is a
  continuous number (price in US dollars), not a category.
- **Target variable:** `SalePrice`
- **Input features:** ~80 features describing the house: size, quality,
  condition, location, age, garage, basement, etc.
- **Output:** a predicted sale price in US dollars.

## 4. Success Metric
- **Main metric: RMSE on log(SalePrice).**
  - House prices are **right-skewed**: most houses are moderately priced and
    a few are very expensive. Taking the log makes the distribution closer
    to normal.
  - On the log scale, errors are **relative**: being $20,000 off on a
    $100,000 house (20%) counts as worse than $20,000 off on a $500,000
    house (4%). That matches how people judge price estimates.
  - It stops a few very expensive houses from dominating training.
- **Secondary metrics (easier for non-technical people to read):**
  - **MAE in dollars:** "on average, our estimate is off by $X"
  - **R²:** how much of the price variation the model explains

## 5. Baseline
The simplest possible model ignores every feature and always predicts the
**median** sale price of the training data.

- Baseline RMSE (log scale): [TODO: fill in after Step 3/6]
- Baseline MAE ($): [TODO]

Every ML model built in this project must clearly beat this baseline.
Otherwise it adds no value.

## 6. Assumptions & Limitations
- **Location:** the data comes from one small US city, so the model won't
  generalize to other cities or countries.
- **Time period:** sales are from 2006–2010, which includes the 2008
  financial crisis. Prices today are very different, so the model is for
  learning and demonstration, not real-world pricing.
- **Outliers:** De Cock recommends removing houses with more than
  4,000 sq ft of above-ground living area (`Gr Liv Area`). A few of these
  were unusual sales (e.g. partial sales) that don't reflect market value.
  This will be checked during EDA.
- **Missing values:** many "missing" values actually mean the feature
  doesn't exist (e.g. no pool, no garage). They must be handled carefully,
  not just dropped.

## 7. Initial Hypotheses
I expect these features to matter most for price:

| Feature | Why I think it matters |
|---|---|
| `Overall Qual` | Material and finish quality: better-built homes cost more |
| `Gr Liv Area` | Bigger living area → higher price |
| `Neighborhood` | Location is one of the biggest drivers of house prices |
| `Year Built` | Newer houses usually need less repair and sell for more |
| `Garage Cars` | Garage capacity reflects house size and convenience |

These hypotheses will be tested during EDA (Step 3).