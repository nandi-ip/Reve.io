import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import io

data = """
FeedbackID,CustomerID,ProductCategory,Rating,FeedbackText,FeedbackDate,Sentiment
FB001,C101,Electronics,4,"Great product, very satisfied!",2023-01-15,Positive
FB002,C102,Books,5,"Absolutely loved this book, a must-read!",2023-01-16,Positive
FB003,C103,Clothing,3,"The fit was a bit off, but material is good.",2023-01-17,Neutral
FB004,C104,Home Goods,2,"Broke after a week, very disappointed.",2023-01-18,Negative
FB005,C105,Food & Beverage,5,"Delicious and fresh, will order again!",2023-01-19,Positive
FB006,C106,Electronics,5,"Fast delivery and excellent performance.",2023-01-20,Positive
FB007,C107,Books,4,"Good read, but a bit slow in the middle.",2023-01-21,Positive
FB008,C108,Clothing,1,"Poor quality, stitching came undone quickly.",2023-01-22,Negative
FB009,C109,Home Goods,4,"Looks great in my living room, good value.",2023-01-23,Positive
FB010,C110,Food & Beverage,3,"It was okay, nothing special.",2023-01-24,Neutral
FB011,C111,Electronics,3,"Works as expected, but battery life could be better.",2023-01-25,Neutral
FB012,C112,Books,5,"Incredibly insightful and well-written.",2023-01-26,Positive
FB013,C113,Clothing,4,"Comfortable and stylish, happy with purchase.",2023-01-27,Positive
FB014,C114,Home Goods,1,"Arrived broken, terrible packaging.",2023-01-28,Negative
FB015,C115,Food & Beverage,4,"Good quality ingredients, a bit pricey.",2023-01-29,Positive
FB016,C116,Electronics,2,"Stopped working after a month, not durable.",2023-01-30,Negative
FB017,C117,Books,3,"Decent story, but didn't grab me.",2023-01-31,Neutral
FB018,C118,Clothing,5,"My favorite new shirt, perfect!",2023-02-01,Positive
FB019,C119,Home Goods,5,"Exceeded expectations, highly recommend.",2023-02-02,Positive
FB020,C120,Food & Beverage,2,"Taste was off, very disappointed.",2023-02-03,Negative
FB021,C121,Electronics,4,"Good value for money, happy with the purchase.",2023-02-04,Positive
FB022,C122,Books,4,"Interesting perspective, learned a lot.",2023-02-05,Positive
FB023,C123,Clothing,3,"Material is nice, but sizing runs small.",2023-02-06,Neutral
FB024,C124,Home Goods,3,"It's okay, serves its purpose.",2023-02-07,Neutral
FB025,C125,Food & Beverage,5,"Absolutely delicious, best I've had!",2023-02-08,Positive
"""
df = pd.read_csv(io.StringIO(data))


file_path = 'dataset.csv'
df = pd.read_csv(file_path)

#display the first 5 rows of the dataframe
print ("First 5 rows of the dataset:")
print (df.head())

#Get information about the dataframe
print ("\nDataFrame Info:")
df.info()

#Check for missing values 
print ("\nMissing Values:")
print(df.isnull().sum())

df['FeedbackDate'] = pd.to_datetime(df['FeedbackDate'])

# Calculate the average rating for each product category
average_ratings = df.groupby('ProductCategory')['Rating'].mean().sort_values(ascending= False)

average_ratings = df.groupby ('ProductCategory')['Rating'].mean().sort_values(ascending= False)
print ('\nAverage Ratings for each product category:')
print(average_ratings)

#VISUALIZATION
#Set a style for the plots 
sns.set_style('whitegrid')


#Plotting average ratings by product category
plt.figure(figsize=(10, 6))
sns.barplot(x=average_ratings.index, y=average_ratings.values, palette='viridis', hue=average_ratings.index, legend=False)
plt.title('Average Ratings by Product Category')
plt.xlabel('Product Category')
plt.ylabel('Average Rating (1-5)')
plt.ylim(0, 5)    #Ratings are from 1-5
plt.xticks(rotation = 45, ha = 'right')
plt.tight_layout()
plt.show()

# Plotting Sentiment Distribution
plt.figure(figsize=(8, 5))
sns.countplot(x='Sentiment', data=df, order=['Positive', 'Neutral', 'Negative'], palette='coolwarm')
plt.title('Distribution of customer Feedback Sentiment')
plt.xlabel('Sentiment')
plt.ylabel('Number of Feedbacks')
plt.tight_layout()
plt.show()

#CONCLUSION AND INSIGHTS
print("\n--- Analysis Summary ---")
print(f"The highest rated product category is: {average_ratings.index[0]} with an average rating of {average_ratings.iloc[0]:.2f}")
print(f"The lowest rated product category is: {average_ratings.index[-1]} with an average rating of {average_ratings.iloc[-1]:.2f}")

sentiment_counts = df['Sentiment'].value_counts(normalize=True) * 100
print("\nSentiment Distribution:")
print(sentiment_counts)
print("\nOverall, the majority of feedback is positive, but there are specific categories and negative sentiments that warrant further investigation.")

