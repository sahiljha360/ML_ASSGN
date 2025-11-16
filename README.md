Project: Handwritten Digit Recognition with a Neural NetworkThis project builds a simple Artificial Neural Network (ANN) to classify handwritten digits from the famous MNIST dataset. We will use the MLPClassifier (Multi-Layer Perceptron) from the scikit-learn library.This project is a practical application of all the core concepts from Unit 4 of your syllabus.Connecting Code to Syllabus (Unit 4)Unit 4 ConceptHow We'll Apply It in This ProjectANN PerceptronThe MLPClassifier is a type of Artificial Neural Network. Each node in its layers acts like a Perceptron.Network TopologyWe will define this using the hidden_layer_sizes parameter. For example, (100, 50) means a feed-forward network with two hidden layers: 100 neurons in the first and 50 in the second.Activation FunctionsWe will choose an activation function, like 'relu', using the activation parameter. This is what allows the network to learn complex, non-linear patterns.Training AlgorithmWe will select the solver, like 'sgd', using the solver parameter.Gradient DescentThe 'sgd' solver is a direct implementation of Stochastic Gradient Descent, which adjusts the network's weights to minimize error.Adjustments of WeightsThis is what happens during the .fit() (training) process. The algorithm uses backpropagation and gradient descent to update the weights.Step-by-Step Project GuideStep 1: Import LibrariesFirst, we need to import all the tools we'll use from scikit-learn and matplotlib.import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler

Step 2: Load and Prepare the DataWe will load the MNIST dataset directly from scikit-learn. This dataset consists of 70,000 images, each 28x28 pixels (784 features in total).# Load data
# This might take a minute the first time you run it
print("Fetching MNIST dataset...")
mnist = fetch_openml('mnist_784', as_frame=False, cache=True)
print("Dataset fetched.")

# X contains the image data (784 pixels per image)
# y contains the labels (the actual digit, 0-9)
X = mnist.data
y = mnist.target

# --- Data Preprocessing (Connects to Unit 1 & 4) ---
# We scale the data for better performance.
# Pixel values range from 0 (black) to 255 (white).
# Gradient Descent (Unit 4) works much faster and more reliably
# when features are on a similar, small scale.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Split Data into Training and Testing Sets ---
# We train the model on 60,000 images and test it on 10,000 new images.
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=10000, train_size=60000, random_state=42
)

Step 3: Configure the Neural Network (MLPClassifier)This is the most important step for Unit 4. We will define our network's architecture.# Create the MLPClassifier model
# This is our Artificial Neural Network
mlp = MLPClassifier(
    # --- Network Topology ---
    # One hidden layer with 50 neurons.
    # Try changing this! e.g., (100, 50) for two layers.
    hidden_layer_sizes=(50,),

    # --- Activation Function ---
    # 'relu' (Rectified Linear Unit) is a common, effective choice.
    activation='relu',

    # --- Training Algorithm / Gradient Descent ---
    # 'sgd' stands for Stochastic Gradient Descent.
    # 'adam' is another popular, efficient optimizer. Let's use adam.
    solver='adam',

    # --- Learning ---
    # This controls how much the weights are adjusted.
    learning_rate_init=0.001,

    # Stop training after 20 full passes (epochs) over the data.
    max_iter=20,

    # Set to True to see the training progress (loss)
    verbose=True,

    # Use a fixed random_state for reproducible results
    random_state=1
)

Step 4: Train the ModelNow, we "fit" the model to our training data. This is when the Adjustment of Weights happens via backpropagation and gradient descent.print("Starting model training...")
# This will run for max_iter (20) epochs
mlp.fit(X_train, y_train)
print("Training complete.")

You will see the loss (error) decrease with each iteration in your console, showing the network is learning!Step 5: Evaluate the Model's PerformanceLet's see how well our trained network does on the 10,000 test images it has never seen before.# Make predictions on the test set
y_pred = mlp.predict(X_test)

# --- Check Performance Metrics (Connects to Unit 1) ---

# 1. Accuracy Score
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# 2. Classification Report
# This shows precision, recall, and f1-score for each digit (0-9).
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 3. Confusion Matrix
# This shows which digits the model gets confused.
# Rows are the TRUE labels, Columns are the PREDICTED labels.
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

Step 6: (Optional) Visualize ResultsLet's look at a few test images to see our model's predictions in action.# Function to plot images with their labels
def plot_predictions(images, true_labels, pred_labels, num_to_show=25):
    plt.figure(figsize=(10, 10))
    for i in range(num_to_show):
        plt.subplot(5, 5, i + 1)
        # Reshape the 784 pixels back into a 28x28 image
        plt.imshow(images[i].reshape(28, 28), cmap='gray')
        
        # Set title color: Green for correct, Red for incorrect
        color = 'green' if pred_labels[i] == true_labels[i] else 'red'
        plt.title(f"True: {true_labels[i]}\nPred: {pred_labels[i]}", color=color)
        
        plt.axis('off')
    plt.tight_layout()
    plt.show()

# We need the *original* unscaled data for plotting
_, X_test_original, _, y_test_original = train_test_split(
    X, y, test_size=10000, train_size=60000, random_state=42
)

# Plot the first 25 predictions
plot_predictions(X_test_original, y_test, y_pred, num_to_show=25)

Next Steps & ChallengesCongratulations! You've built and trained a neural network. To experiment further and master the Unit 4 concepts, try:Change the Network Topology: How does the accuracy change if you use hidden_layer_sizes=(100,)? What about two layers, like hidden_layer_sizes=(50, 25)?Change the Training Algorithm: Switch the solver from 'adam' to 'sgd'. Does it take longer to train? Is the accuracy different?Change the Activation Function: Change activation from 'relu' to 'tanh' (hyperbolic tangent). How does this affect the result?Train for Longer: Increase max_iter from 20 to 50. Does the accuracy improve?