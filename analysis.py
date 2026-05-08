import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder


df = pd.read_csv('C:\\Users\\user\\Desktop\\Decodes Internship\\data\\TV Shows - Netflix.csv')
print(df.head())
print(df.info())
print(df.shape)
print(df.size)
print(df.columns)
print(df.dtypes)
# #Data Cleaning
print(df.isnull().sum())
#checking for duplicates
print(df.duplicated().sum())
df["Year"] = df["Year"].astype(int)
# IMDB_Rating as float
# df["IMDB_Rating"] = df["IMDB_Rating"].astype(float)
#removing duplicates
df.drop_duplicates(inplace=True)
#colums name lower case
df.columns = df.columns.str.lower()
#removing leading and trailing spaces
df.columns = df.columns.str.strip()
#removing special characters
df.columns = df.columns.str.replace('[^a-zA-Z0-9_]', '',
                                        regex=True)
#removing spaces in column names
df.columns = df.columns.str.replace(' ', '_')
#removing duplicates after cleaning
print(df.duplicated().sum())
#preprocessing
#encoding categorical variables
le = LabelEncoder()
for col in ['Titles', 'Rating']:
    if col in df.columns:
        df[col] = le.fit_transform(df[col].astype(str))
# Step 12: Highest Rated Shows
print(df.sort_values(by="imdb_rating", ascending=False).head(10))

# Step 16: Average IMDb Rating
print(df["imdb_rating"].mean())
# Step 13: Filter Netflix Shows Only
print(df[df["netflix"] == 1])
# Step 14: Count Shows by Rating
print(df["rating"].value_counts())
# Step 15: Count Shows by Year
print(df["year"].value_counts())

df["imdb_rating"].describe()
df["imdb_rating"].median()
df["imdb_rating"].var()
df["imdb_rating"].skew()

Q1 = df["imdb_rating"].quantile(0.25)
Q3 = df["imdb_rating"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers = df[(df["imdb_rating"] < lower) | (df["imdb_rating"] > upper)]
print(outliers)

df["era"] = pd.cut(df["year"], bins=[1980,1999,2009,2015,2020],
                   labels=["Pre-2000","2000s","2010–2015","2016–2019"])
df.groupby("era")["imdb_rating"].mean()
# Step 1 — Define top10 first
# Define the figure and axes first
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

top10 = df.sort_values("imdb_rating", ascending=False).head(10)
axes[0, 1].barh(top10["titles"], top10["imdb_rating"], color="#e50914")

axes[0,0].hist(df["imdb_rating"], bins=10)   # histogram
axes[0,1].barh(top10["titles"], top10["imdb_rating"])  # bar chart
df["era"] = pd.cut(df["year"], bins=[1980, 1999, 2009, 2015, 2020],
                   labels=["Pre-2000", "2000s", "2010–2015", "2016–2019"])
era_trend = df.groupby("era", observed=True)["imdb_rating"].mean().round(2)
era_trend.plot(kind="bar", ax=axes[1, 0], color="#e50914", edgecolor="white")
era_trend.plot(kind="bar", ax=axes[1,0])     # trend bar
counts = df["netflix"].value_counts().sort_index()
labels = ["Non-Netflix", "Netflix"]
axes[1, 1].pie(counts, labels=["Non-Netflix", "Netflix"], 
               autopct="%1.1f%%", colors=["#564d4d", "#e50914"], startangle=90)
axes[1,1].pie(counts, labels=labels)         # pie chart
plt.tight_layout()
plt.show()