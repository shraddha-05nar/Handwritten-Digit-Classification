
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report

# Load the previously trained model
model = tf.keras.models.load_model("digit_cnn.keras")

# Load test images
(_, _), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

# Apply identical preprocessing
x_test = x_test.astype("float32") / 255.0
x_test = np.expand_dims(x_test, axis=-1)

# Predict all test images
probabilities = model.predict(x_test)
predictions = np.argmax(probabilities, axis=1)

# Detailed classification report
print(classification_report(y_test, predictions))

# Generate confusion matrix
cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(10)
)

display.plot(
    ax=ax,
    cmap="Purples",
    colorbar=False
)

plt.title("CNN Handwritten Digit Classification")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

# Visualize incorrect predictions
incorrect = np.where(predictions != y_test)[0]

if len(incorrect) > 0:
    fig, axes = plt.subplots(3, 5, figsize=(12, 8))

    for ax, idx in zip(axes.flat, incorrect[:15]):
        ax.imshow(x_test[idx].squeeze(), cmap="gray")
        ax.set_title(
            f"Actual: {y_test[idx]}\n"
            f"Predicted: {predictions[idx]}"
        )
        ax.axis("off")

    for ax in axes.flat[min(15, len(incorrect)):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("incorrect_predictions.png", dpi=300)
    plt.show()
