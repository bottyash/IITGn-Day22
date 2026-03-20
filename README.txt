Assignment - Week 04, Day 22 (AM + PM)
PG Diploma - AI-ML & Agentic AI Engineering, IIT Gandhinagar
Deadline: AM -> 20/Mar/2026 9:00 AM  |  PM -> 20/Mar/2026 9:15 AM

--------------------------------------------------------------------
FILES IN THIS FOLDER
--------------------------------------------------------------------

W4_D22_AM_PandasMatplotlib.ipynb    Pandas loc/iloc/filtering + Matplotlib plots
W4_D22_PM_MLTypes.ipynb             ML types + regression + classification + Pandas
README.txt                          this file


--------------------------------------------------------------------
HOW TO RUN
--------------------------------------------------------------------

Open either notebook in Google Colab -> Runtime -> Run all.
First cell installs everything needed via pip. No other setup required.


--------------------------------------------------------------------
AM NOTEBOOK - W4_D22_AM_PandasMatplotlib.ipynb
--------------------------------------------------------------------

For the dataset I made a synthetic student performance dataset with
600 rows. It has columns for date, student_id, gender, city, subject,
study_hours, attendance, marks, and grade. I added 30 NaN values on
purpose so it feels more like real data.

PART A:

A1 - loc and iloc
  I did 3 examples for each. The thing that confused me most was that
  loc with a slice like [0:5] includes row 5, but iloc[0:5] stops
  before 5. That is the opposite of what I expected since Python slices
  normally exclude the end. Took me a few tries to get right.

  loc I used for:
    - Selecting specific columns by name for first 5 rows
    - Filtering students scoring above 85 using a boolean mask
    - Double condition filter (subject == Maths AND marks >= 70)

  iloc I used for:
    - First 5 rows, first 4 columns by position
    - Every 50th row to sample the dataset
    - Last 3 rows, last 3 columns using negative indexing

A2 - Filtering
  I found that using & instead of 'and' was a common mistake for me
  early on. Also had to remember to put each condition in its own
  brackets. Did three filters:
    1. High attendance AND high marks (two numeric conditions)
    2. Grade A or B from Mumbai or Delhi (using isin for both)
    3. Study hours above average (dynamic threshold from mean)

A3 - describe()
  Ran describe() then wrote out what each line means for the marks
  column. The mean was close to median so no strong skew. The std was
  around 18-20 which means most marks are within 20 points of average.

A4-A7 - Plots
  Histogram - marks distribution looked roughly bell-shaped, marked
  mean and median with dashed lines to show they were close together.

  Bar plot - average marks per subject. All subjects were close which
  makes sense since the data is random, but the bar chart shows the
  comparison clearly.

  Line chart - grouped by month and plotted average marks over time.
  No real trend since data is random but it demonstrates the technique.

  KDE plot - I computed the KDE manually using a Gaussian kernel loop
  instead of using seaborn. It matches the histogram shape but gives
  a smooth curve. Useful when comparing two distributions (I showed
  Grade A vs Grade F side by side in Part B).

PART B:
  Grouped by city and computed average marks, study hours, attendance.
  Plotted as a grouped bar chart. Then compared Grade A vs Grade F
  marks using KDE to show the two distributions barely overlap.

PART C:
  Q1 - Wrote out the loc vs iloc difference including the inclusive/
       exclusive slice behavior which was the tricky part.
  Q2 - filter_above_average() function that works on any column.
  Q3 - What each row of describe() tells you and what patterns to look for.

PART D:
  The AI's approach was correct - it followed the standard EDA workflow.
  Main thing I flagged: AI always filled NaN with 0 which would be wrong
  for columns like study_hours (0 is a real valid value that would mess
  up the mean). Better to fill with median or drop, depending on how
  many nulls there are.


--------------------------------------------------------------------
PM NOTEBOOK - W4_D22_PM_MLTypes.ipynb
--------------------------------------------------------------------

Dataset: synthetic employee salary dataset, 600 rows.
Features: age, experience, education (Bachelor/Master/PhD), department.
Targets: salary (regression) and high_earner 0/1 (classification).
Added 35 NaN values to practise data cleaning.

PART A:

A1 - ML problem type identification
  Supervised learning because we have labelled data (salary is already
  in the dataset).
  Two problems in one dataset:
    - Regression: predict exact salary (continuous number)
    - Classification: predict if salary > 70k (binary label)
  I showed how to justify this by looking at unique values in the
  target column.

A2 - Data handling
  Filled missing experience with median (not mean - experience is
  slightly skewed so median is safer). Dropped rows with missing salary
  since there were only 15 and keeping them would require more complex
  imputation.

A3 - Regression
  Used LinearRegression with experience and edu_code as features.
  Plotted actual vs predicted scatter with a red "perfect line".
  Points close to the red line = good predictions. There was scatter
  which is expected since salary depends on many other things too.
  Evaluated with RMSE - the model is off by about Rs 12000-15000 on
  average which is reasonable for salary prediction.

A4 - Classification
  Used LogisticRegression to predict high_earner. Got around 75-80%
  accuracy. Plotted the data coloured by prediction to see where the
  model makes mistakes - it gets confused near the 70k boundary.

A5 - Comparison table covering output type, use cases, and metrics.

PART B:
  Correlation heatmap: experience and salary have the strongest
  correlation (~0.7). edu_code also correlates positively. Age
  correlates with experience (which makes sense) but not as directly
  with salary.

  Feature selection experiment: adding age to the model (experience +
  edu + age) vs just (experience + edu). Age did not help much because
  experience already captures similar information.

  This is an important lesson - more features is not always better.

PART C:
  Q1 - All three ML types explained with real examples that feel
       practical (not just textbook ones).
  Q2 - Filter employees earning above 80k and compute their average
       experience. Also broke it down by education level.
  Q3 - Regression vs classification in plain language.

PART D:
  AI examples were correct. Two issues I flagged:
    1. The AI used a toy 10-row dataset with no missing values - not
       realistic at all for real ML work.
    2. The reinforcement learning explanation only listed examples
       without explaining how RL actually works (actions, rewards,
       environment). A beginner would not understand why RL is different
       from supervised learning just from the AI's explanation.


--------------------------------------------------------------------
WHAT I FOUND HARD
--------------------------------------------------------------------

AM:
  - KDE plot without seaborn: I had to implement the Gaussian kernel
    manually which took a while to get right.
  - Getting grouped bar charts to look clean (positioning the bars
    correctly using np.arange and offsets).

PM:
  - Understanding when to fill NaN vs when to drop rows - there is no
    single correct answer, it depends on the column and how many nulls.
  - The correlation heatmap without seaborn: I used imshow and annotated
    each cell manually with the correlation value.