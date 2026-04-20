#  CSAT Prediction & Analysis using Machine Learning

##  Project Overview
This project focuses on predicting **Customer Satisfaction (CSAT)** scores using machine learning and analyzing key factors that influence customer experience. It combines **data preprocessing, feature engineering, exploratory data analysis (EDA), and model building** to deliver actionable insights.

---

##  Objective
- Predict CSAT score based on customer interaction data  
- Identify key drivers of customer satisfaction  
- Provide insights to improve customer service operations  

---

##  Dataset Description
The dataset includes:
- Order details (order time, issue reported time)
- Response timestamps  
- Issue categories  
- Customer remarks (text data)  
- CSAT score (target variable)  

---

##  Data Preprocessing
- Cleaned column names  
- Converted datetime columns  
- Handled missing values  
- Dropped irrelevant columns  
- Encoded categorical variables  

---

##  Feature Engineering
-  Response Time = Issue responded − Issue reported  
-  Order-to-Issue Time = Issue reported − Order time  
-  Extracted hour and day of week  
- Applied TF-IDF on customer remarks  

---

##  Exploratory Data Analysis (EDA)
Key insights:
- Longer response time reduces CSAT  
- Certain issue categories have lower satisfaction  
- Customer feedback highlights issues like delays and refunds  
- Time of reporting impacts satisfaction  

---

##  Models Used
- Artificial Neural Network (ANN)  
- XGBoost Regressor  

###  Evaluation Metric
- Mean Absolute Error (MAE)

###  Final Model
- XGBoost selected due to better performance and stability  

---

##  Deployment
- Built an interactive web app using **Streamlit**
- Users can input parameters and get real-time CSAT predictions  

---

##  Tech Stack
- Python  
- Pandas, NumPy  
- Scikit-learn  
- TensorFlow (ANN)  
- XGBoost  
- Streamlit  

---

## 📂 Project Structure
