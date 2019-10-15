# Students Information

| Name | Class ID | Email |
| :------: | :------: | :------: |
| Muhammed Mohzary | 20| mm3qz@mail.umkc.edu |
| Khalid Dhabbah | 13 | kmdk2t@mail.umkc.edu |


Please find the [Video Link here](https://youtu.be/SFFu3MgRB3k)
# Section 1: Basic Python Programming
## Introduction
In section 1 we explain how we solve lab 1 problems 1, 2, 3, and 4. In this section problems, we illustrate how we used tuples, lists, dictionaries, functions, web scraping,  and object-oriented programming to solve the first four questions. In the first question, we write a Python script to return the longest substring without repeating characters from user input. In question 2, we convert tuple data into a sorted dictionary with a collection of key values data. In the third question,  we write a Python program to implement an airline booking reservation management system using object-oriented programming.	 In question 4, we write a Python program to retrieve the comparison of the clustering algorithms from the scikit-learn website using a web scraping technique.

## Objectives
Section 1 objectives are as follows:
1. To write a Python program to return the longest substring without repeating characters.
2. To convert tuple data into a sorted dictionary with a collection of key values data.
3. To build an airline booking reservation management system using object-oriented programming.
4. To use web scraping package to fetch a web page content.
## Approaches/Methods
In order to return the longest substring without repeating characters, as shown in figure 1 we write a Python program that accepts user input and then processes the input string to find the longest substring without characters repetition. To process the user input we create a function that will create two variables. First variable is for the user input and the second variable is for the longest substring. We used for loop to get every single character in the input string and compare it with the longest variable it will empty the set if there is an existing character. When the for loop stops it will return the longest substring.
As shown in figure 2 to convert tuple data into a sorted dictionary with a collection of key values data, we write a Python program that iterates through tuple items and inserts them to a dictionary as key and value, a student is a key, the course is the value. So, in each loop, if the student (key) already exists in the student dictionary it will append the course (value) to the student (key). if the student (key) does not exist in the student dictionary it will create a new key and add the course (value) to that student (key).
To build an airline booking reservation management system using object-oriented programming, we create four classes which are Flight, Person, Employee, and Passenger. Flight class focuses on flight information such as its ID, departure and destination places. It also has a variable for how many stops the flight will take. The class stores the person Id as a private ID, and it stores the type of the person, which means it will determine whether the person is an employee or a passenger. Person class takes the data of the flights, passengers, and employees. It also inherits from the Flight class. Employee class inherits from the Flight class, and it takes care of the pilot data. Passenger class is where we can add people for a flight. It is similar to the others in how it inherited the flight data. Both classes, Flight and Person, are for storing the data whereas the others are used to insert the data.
Finally, we write a Python program to retrieve the comparison of the clustering algorithms from the scikit-learn website using a web scraping technique. In this question, we used the BeautifulSoup module to handle the web page content. First, we use requests with get() function to fetch the scikit-learn web page content. Then, we parse scikit-learn web page content and assign it to BeautifulSoup object. After that, we used find() function to fetch table with class name. Next, as shown in figure 4 Program will iterate through rows and columns and get text contents and write table content to a text file.

## Evaluation & Discussion
In the evaluation part, to evaluate our work we will show some screenshots of code and the output of each question.
### Question 1:
The input is ababcdxa and the output is abcdx
![Figure1](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure1.png)
Figure (1): a python program to return the longest substring without repeating characters

### Question 2:
![Figure2](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure2.png)
Figure (2): a sorted dictionary with a collection of key values data

### Question 3:
![Figure3](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure3.png)
Figure (3): an airline booking reservation management system using OOP 

### Question 4:
![Figure4](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure4.png)
Figure (4): Web scraping using BeautifulSoup 

## Conclusion
In conclusion, in section 1 we discussed how we solve the first four questions in Lab 1. We show how we used tuple and dictionary to solve question 2. Also, we show how we used object-oriented programming to build an airline booking reservation management system. Moreover, we show how we used BeautifulSoup to fetch unstructured data from web pages using web scraping.

# section 2: Machine Learning Programming

## Introduction
In section 2 we explain how we solve lab 1 problems 5, 6, and 8. In this section, we demonstrate our machine learning programming skills to solve some real-life problems using machine learning. We used the Scikit-learn machine learning library to build three machine learning models using different machine learning techniques. In question 5 and 8, we used a supervised learning technique to build our models because we have labeled dataset. For example, in question 5 we used three classification algorithms Naïve Bayes, SVM and KNN to predict if the patient has liver problems or not. In question 8 we used multiple linear regression to predict video games global sales. In question 6, we used unsupervised learning techniques to build our model because our dataset is not labeled. We used the clustering algorithm which is K-means to divide applications in google play store into three clusters based on their popularity in the application store.

## Objectives
Section 2 objectives are as follows:
1. To Perform exploratory data analysis on three different datasets.
2. To apply the three classification algorithms Naïve Bayes, SVM and KNN on one of our datasets and compare the result.
3. To apply K-means on the dataset and visualize the clusters using matplotlib module.
4. To build a Multiple Linear Regression model and show the evaluation matrics.

## Approaches
Examples of approaches we used in this section are removing null values using two different methods. First, we fill some null values using fillna() function with this method we fill null values using mean() function to replace null values with the mean value. Second, sometimes we get few records with null values so we decided to use dropna() function to remove rows with null values.
![Figure5](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure5.png)

Figure (5): handling null values

# Workflow
Figure 5 shows our workflow to solve machine learning programming section. First, we fetch dataset. Second, we perform exploratory data analysis like remove unneeded features and null values. Third, we split datasets into two parts, the first part will be used to train our models, and the second part will be used to predict and evaluate our model. Fourth, we train our models. Finally, we predict and evaluate the models.

![Figure6](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure1.png)
Figure (6): Workflow

## Datasets (if applicable)
 In this section, we used three different datasets. The first dataset we used in q5 is the Indian liver patient record, we get the dataset from UCI Machine Learning Repository. It contains 416 liver patient records and 167 non liver patient records. The goal is to use classification algorithms to train our model and help to predict if the patient has a liver illness. Examples of columns it has are the age of the patient, gender, Protein, albumin and Globulin Ratio, and the target column.
The second dataset we used in q6 is the Google play store application dataset. We get this dataset from Kaggle.com it is a great source for machine learning datasets. Our goal is to divide the applications into similar groups based on the features they have. The dataset contains features like genres, reviews, and ratings. We used numeric features to train and evaluate our model.
Finally, the third dataset we used in q8 is video games global sales. The source of this dataset is Kaggle.com. It contains the following features game Name, platform, genre, total of global sales, critic score, and user count. We used multiple linear regression to predict global sales total for each game.

## Evaluation & Discussion
After we performed exploratory data analysis on the Google play store application dataset. We start training our model using the K-means algorithm. First, we choose the features contains numeric values. Then, we used the Elbow method to find out which clusters number best fits our dataset training. As shown in figure 7  the result of this step indicates that three clusters group is the best number to train our model. So, we train our model again using three clusters. As shown in figure 8 to evaluate our model after prediction we retrieve the silhouette score. The silhouette score of our model is 0.95.
![Figure7](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure7-1.png)
![Figure7](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure7-2.png)

Figure (7): K-means training using Elbow method 

![Figure8](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure8.png)
Figure (8): The silhouette score of our model

As shown in figure 9 applications can be divided into three groups.
![Figure8](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure8.png)
Figure(9) Google Play Store Application clusters

After we performed exploratory data analysis on the video game sales dataset we find the correlated features to the target column which is global sales. Then, we split our dataset into two sections training and test datasets. After that, we train our model using linear regression. To evaluate our model after prediction we used R^2 and Root Mean Square Error (RMSE). The R^2 score is 0.99 and the RMSE is 0.0052.

![Figure10](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure10-1.png)

![Figure10](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure10-2.png)

Figure(10): correlated features to the target column (global sales)

![Figure11](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure11-1.png)

![Figure11](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure11-2.png)

Figure(11): R^2 and RMSE values, and final result.

After we performed exploratory data analysis on the Indian liver patient record in q5, we used classification algorithms such as  Naïve Bayes, SVM, and KNN to predict if the patient has liver problems or not. The result indicates that all three model scores were 100.

![Figure12](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure12.png)

Figure(12): classification Models results.

## Conclusion 
We implement a model to predict if the patient has liver problems or not using Naive Bays, SVM, and KNN. The prediction score was 100. Also, we create a model to divide applications in GooglePlay Store into three cluster groups using the K-means algorithm. W evaluate our model using the silhouette score, it was 0.95. Finally, we used multiple linear regression to predict global sales of video games. We used R^2 and Root Mean Square Error (RMSE) to evaluate our model. The R^2 score is 0.99 and the RMSE is 0.0052.

# Section 3: Natural Language Processing Programming
## Introduction
In this section, we explain our work on NLP question number 7. We fetch text data from the given file in the question. Then, we summarize the text file using the NLTK library. 

## Objectives
Section 3 objectives are as follows:
1. To fetch text data from a file.
2. To tokenize the text into words.
3. To apply the lemmatization technique on each word.
4. To show Trigram for the tokenize word.
5. To find the top 10 of the most repeated trigrams
6. To return sentences with the most repeated tri-grams

## Approaches and Workflow
To solve this question we first install nltk library and its components. First, we fetch text data from a file. After that, we use words tokenize to get all words from the input file. Next, we apply the lemmatization technique on each word. Then, we used nltk  Trigram function for the tokenize word. As a result, we get a list of tuples of repeated words. After that, we find the top 10 of the most repeated trigrams using the collection counter. Finally, we return sentences that contain the most repeated trigrams.

## Evaluation & Discussion
In this section, we will show the code output:
![Figure13](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure13.png)
### To tokenize the text into words
![Figure14](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure14.png)
### To apply the lemmatization technique on each word.
![Figure14](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure14.png)
### To find the top 10 of the most repeated trigrams
![Figure15](https://raw.githubusercontent.com/mohzary/python-deep-learning-f19/master/Lab%201/Documentation/Figure15.png)
### To return sentences with the most repeated tri-grams

## Conclusion
In this section, we show how we used NLTK to perform some natural language processing tasks on input text file. We fetch text data from a file. After that, we use words tokenize to get all words from the input file. Next, we apply the lemmatization technique on each word. Then, we used nltk  Trigram function for the tokenize word. As a result, we get a list of tuples of repeated words. After that, we find the top 10 of the most repeated trigrams using the collection counter. Finally, we return sentences that contain the most repeated trigrams.

