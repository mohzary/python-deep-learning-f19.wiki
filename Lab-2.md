# Students Information

| Name | Class ID | Email |
| :------: | :------: | :------: |
| Muhammed Mohzary | 20| mm3qz@mail.umkc.edu |
| Khalid Dhabbah | 13 | kmdk2t@mail.umkc.edu |


Please find the [Video Link here](https://youtu.be/OqbB3sNxMGM)

# Introduction

In this report, we explain how we solve lab 2 problems 1 to 7 using deep learning algorithms. We illustrate how we used a sequential model API to implement Linear Regression, Logistic Regression, CNN model for image and text classification, LSTM for text classification. Also, we used a functional model API to implement the image autoencoder. In the first question, we built a Linear Regression model to predict insurance cost. In question 2, we created a Logistic Regression model to predict the presence of heart disease in the patient. In the third question,  we developed an image classification model using CNN to predict monkey type from the image.	 In question 4, we created a text classification model using CNN to predict the sentiment for the movie reviews data set. In question 5, we built a text classification model using LSTM to predict the sentiment for the movie reviews data set. In question 6, we used a Grid Search technique for hyperparameters tuning to improve the accuracy of our text classification model. In question 7, we used the autoencoder model to show the encoding and decoding of images from the MNIST dataset.

# Objectives

- The main objectives of this lab are as follows:

1. To implement Linear and Logistic Regression models using Keras.

2. To build CNN models for text and image classification.

3. To create LSTM model for text classification.

4. To learn how to use hyperparameters tuning to improve model accuracy.

5. To learn how to implement the autoencoder model for image reconstruction.

# Approaches/Methods

In question 1, we built a linear regression model to predict the insurance cost. First, we load our dataset from Kaggle. To select our model features we find out the most correlated features to our target which is the insurance cost. After that, we normalize our data to make it ready for training. Then, we build our sequential model which consists of an input layer, 3 hidden layers, and an output layer. We use mean_squared_error for the loss function and Adam for the optimizer. We set the epochs to be 50. Then, we train our model and evaluate on the test dataset the loss score was 0.0105 and the mean squared error was 0.01008. To improve our model accuracy further, we change some parameters and train our model again. As shown in the figure below, the results indicate that there is no significant change after we change the learning rate, batch size, and optimizer.

| ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure1.png) | ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure2.png) |
| :------: | :------: | 
| Model loss score in the first training time | Model loss score in the second training time | 



In question 2, we built a logistic regression model to predict heart disease on patients’ datasets from the Cleveland database. First, we load our dataset from Kaggle. After that, we normalize our data to prepare it for training. Then, we build our sequential model which consists of an input layer, 1 hidden layer, and an output layer. We use binary_crossentroby for the loss function and Adam for the optimizer. We use relu, and sigmoid for activation functions. We set the epochs to be 50. Then, we train our model and evaluate on the test dataset the loss score was 0.40 and the accuracy was 81%. 

| ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure3.png) | ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure4.png) |
| :------: | :------: | 
| Loss score in the validation and training | Accuracy in the validation and training | 


To improve our model accuracy further, we add a Dropout layer and one more Dense layer before the output layer. We also change the learning rate. As shown in the figure below, the results indicate that model accuracy increased to 83%, and the loss score decreased to 0.37 from 0.40.

| ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure5.png) | ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure6.png) |
| :------: | :------: | 
| Loss score in the validation and training | Accuracy in the validation and training | 


In question 4 and 5, we create a text classification models to classify the sentences based on writer sentiment. In question 4, we built a CNN model to predict the sentiment in movie reviews. First, we load our dataset from Kaggle. Then, we merge negative and somewhat negative labels to one label as negative, we did the same to positive reviews as well. Next, we get all the sentences and save them in X variable, and the label in the Y variable. After that, we tokenize sentences and get vocabulary to make them ready for training. After that, we encode our label to provide a vector for each label. Then, we build our sequential model which consists of an input layer, 7 hidden layers, and an output layer. We used the CONV1D layer with a filter of size 250. We set our vocabulary size to 10000 and feature size to 300. We use ategorical_crossentropy for the loss function and Adam for the optimizer. We set the epochs to be 25. Then, we train our model and evaluate on the test dataset the loss score was 0.69 and the accuracy was 74.69%. 
 
| ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure7.png) | ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure8.png) |
| :------: | :------: | 
| Loss score and accuracy  in the training | Loss score and accuracy the validation | 


After that, we used the LSTM model on the same dataset to see if we can improve the accuracy. We used the same methods we used in question 4 except for the model it was different. We have added 2 hidden layers and one of them is an Embedding layer and the second one is LSTM. Then, we train our model and evaluate it on the test dataset, the loss score was 0.63 and the accuracy was 74.83%.

| ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure9.png) | ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure10.png) |
| :------: | :------: | 


So, the performance in both CNN and LSTM was similar, we try using hyperparameters tuning to check if we can improve the performance of our two models, but it was not useful in this dataset. We believe that the dataset has a lot of duplicate sentences and short sentences we remove all of them but accuracy has not improved. In question 6, we sued the GridSearchCV hyperparameter optimization technique.

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure11.png)


![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure12.png)

In question 7, we apply Autoencoders on the MNIST dataset and show the encoding and decoding of a particular image. First, we load our dataset from MNIST. After that, we normalize and reshape the image matrix. Then, we build our functional model which consists of an input layer within an input shape of size 784, 1 encoder layer, and an output layer or we can call it a decoder layer that has the same size of the input layer. We use binary_crossentroby for the loss function and (adadelta) for the optimizer. We use relu, and sigmoid for activation functions. We set the epochs to be 50. Then, we train our model and evaluate on the test dataset the loss score was 0.10 and the accuracy was 81.30%.

| ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure13.png) | ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure14.png) |
| :------: | :------: | 


Then, we tried the encoding and decoding on images, the result is shown in the figure below.

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure15.png)

# Workflow

The figure below shows our workflow to solve deep learning programming questions. First, we fetch the dataset. Second, we perform exploratory data analysis like remove unneeded features and null values. Third, we split datasets into two parts, the first part will be used to train our models, and the second part will be used to predict and evaluate our model. Fourth, we train our models. Fifth, we predict and evaluate the models. If we get a low accuracy score we change some parameters and re-train our model again and compare the training results with the previous result. 

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure16.png)

# Datasets 

 In this Lab, we used 5 different datasets. The first dataset we used in q1 is the health insurance data, we get the dataset from Kaggle. It contains 1338 records. The goal is to use linear regression to train our model and help predict the insurance cost. Examples of columns are the age, gender, number of children, region, and cost.
The second dataset we used in q2 is heart disease UCI. We get this dataset from Kaggle.com. Our goal is to predict the presence of heart disease in patients. The dataset contains features like age, gender, chest pain type blood pressure, and blood sugar. We used numeric features to train and evaluate our model.
The third dataset we used in q3 is the 10 Monkey species. The source of this dataset is Kaggle.com. It contains training and validation datasets. It is an image dataset, image size is 400 * 300 and the image format is jpeg. We used CNN to classify monkeys in the image to the right type.
The fourth dataset we used in q4, q5, and q6 is the movie reviews dataset. We get this dataset from Kaggle.com. Our goal is to perform sentiment classification on the review. We used CNN, LSTM, and hyperparameters tuning on this dataset.
Finally, we used the MNIST images dataset to apply autoencoder on images to reconstruct them using encoder and decoder models.
 
# Parameters

The main parameters that we focus on in every model we create are the batch size and loss function we make sure we select the right loss function that fits with model outputs. Also, we focus on selecting the most useful optimizers, we used Adam optimizer in most of the models we create. Also, we used the epochs parameter with different values based on the case and the type of model we are using.

# Evaluation and Discussion

In this section, we will show some screenshots of the code and the output of each question.

## Question(1):

Model:

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure17.png)

**Result:**

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure18.png)

**Tensorboard:**

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure19.png)

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure20.png)

## Question(2):

Model:

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure21.png)

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure22.png)

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure23.png)

## Question(3):

Model:


![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure24.png)

**Result:**

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure25.png)

| ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure26.png) | ![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure27.png) |
| :------: | :------: | 

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure28.png)

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure29.png)


## Question(4):

Model:

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure30.png)

**Result:**

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure31.png)

## Question(5):

Model:

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure32.png)

**Result:**

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure33.png)

## Question(6):

Model:

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure34.png)

**Result:**

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure35.png)

## Question(7):

Model:

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure36.png)

**Result:**

![image](https://github.com/mohzary/python-deep-learning-f19/blob/master/Lab%202/Documentation/Figure37.png)

# Conclusion

In Lab 2 report, we explain how we used Linear Regression, Logistic Regression, CNN model for image and text classification, and LSTM for text classification. Also, we show how we implement the image autoencoder. First, we built a Linear Regression model to predict insurance cost. We also create a Logistic Regression model to predict the presence of heart disease in the patient. We developed an image classification model using CNN to predict the monkey type from the image. For text classification, we created two models which are LSTM and CNN to predict the sentiment for the movie reviews dataset. We also used a Grid Search technique for hyperparameters tuning to improve the accuracy of our text classification models. Finally, we used the autoencoder model to show the encoding and decoding of images from the MNIST dataset.
