from tensorflow.keras.layers import (
    Conv2D,
    Conv2DTranspose,
    Dense,
    Dropout,
    Input,
    MaxPooling2D,
    ZeroPadding2D,
    concatenate,
)
from termcolor import colored


# Compare the two inputs
def comparator(learner, instructor):
    for a, b in zip(learner, instructor):
        if tuple(a) != tuple(b):
            print(
                colored("Test failed", attrs=["bold"]),
                "\n Expected value \n\n",
                colored(f"{b}", "green"),
                "\n\n does not match the input value: \n\n",
                colored(f"{a}", "red"),
            )
            raise AssertionError("Error in test")
    print(colored("All tests passed!", "green"))


# extracts the description of a given model
def summary(model):
    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    result = []
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.InputLayer):
            descriptors = [
                layer.__class__.__name__,
                layer.batch_input_shape,  # use batch_input_shape instead
                layer.count_params(),
            ]
        else:
            descriptors = [
                layer.__class__.__name__,
                layer.output_shape,
                layer.count_params(),
            ]
        # Add extra descriptors for specific layer types
        if isinstance(layer, tf.keras.layers.Conv2D):
            descriptors.append(layer.padding)
            descriptors.append(layer.activation.__name__)
            descriptors.append(layer.kernel_initializer.__class__.__name__)
        if isinstance(layer, tf.keras.layers.MaxPooling2D):
            descriptors.append(layer.pool_size)
            descriptors.append(layer.strides)
            descriptors.append(layer.padding)
        if isinstance(layer, tf.keras.layers.Dropout):
            descriptors.append(layer.rate)
        if isinstance(layer, tf.keras.layers.ZeroPadding2D):
            descriptors.append(layer.padding)
        if isinstance(layer, tf.keras.layers.Dense):
            descriptors.append(layer.activation.__name__)
        result.append(descriptors)
    return result
