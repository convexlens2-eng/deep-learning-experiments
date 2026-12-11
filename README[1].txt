CSA3007 – Deep Learning: Complete code for all 5 experiments

REQUIREMENTS
1. Use Python 3.10 or 3.11 if possible.
2. In the PyCharm terminal, run:
   pip install tensorflow numpy pandas matplotlib seaborn scikit-learn

HOW TO RUN
Run each .py file separately from PyCharm, starting at the top.

DATASET SETUP
Experiment 1 (MNIST):
Create MNIST_Dataset beside the Python file and place the four original .gz files inside:
- train-images-idx3-ubyte.gz
- train-labels-idx1-ubyte.gz
- t10k-images-idx3-ubyte.gz
- t10k-labels-idx1-ubyte.gz
Do not unzip them. The script reads the gzip files directly.

Experiment 2 (SMS Spam):
Extract the UCI SMS Spam Collection download. Create SMS_Dataset beside the Python file
and put the file named SMSSpamCollection inside it. It should be the tab-separated
file with one label (ham/spam) and one message per row.

Experiment 3 (California Housing):
The script uses sklearn's fetch_california_housing. On first run, it may download the
dataset automatically and needs an internet connection.

Experiment 4 (Iris) and Experiment 5 (Breast Cancer):
These datasets are included with scikit-learn; no manual download is needed.

OUTPUTS
Each script prints dataset details and evaluation results, and displays sample records/images,
training curves and evaluation plots. The MNIST script shows real handwritten digit images.
The other datasets are tabular, so their sample records and feature-distribution/scatter plots
are shown instead of photographs.

METRICS
Experiments 1, 2, 4 and 5 are classification tasks and report accuracy, precision, recall,
F1-score and a confusion-matrix heatmap.
Experiment 3 is regression, so it reports MAE, MSE, RMSE and R-squared, with actual-vs-
predicted and loss graphs. A confusion matrix and classification F1-score are not suitable
for a regression task.

IMPORTANT
Run the complete file, not just the evaluation section. Each script creates and trains its
own model before calculating the metrics, so you will not get "model is not defined".
