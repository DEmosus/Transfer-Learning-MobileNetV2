# Transfer Learning with MobileNetV2

This project demonstrates **transfer learning** using MobileNetV2 for binary image classification (alpaca vs not alpaca).  
It is structured as a Jupyter Notebook with detailed explanations, code blocks, and visualizations for study and future reference.

---

## 📂 Project Structure

1. **Dataset Preparation**
   - Load images using `image_dataset_from_directory`.
   - Split into training (80%) and validation (20%).
   - Apply caching, shuffling, and prefetching for performance.

2. **Data Augmentation**
   - Random horizontal flips.
   - Random rotations up to 20%.
   - Visualize augmented samples to confirm transformations.

3. **Preprocessing and Base Model**
   - Use `preprocess_input` to scale pixel values to `[-1,1]`.
   - Load MobileNetV2 with ImageNet weights.
   - Inspect final layers (`global_average_pooling2d`, `predictions`).
   - Decode predictions to human-readable ImageNet classes.

4. **Custom Transfer Learning Model**
   - Input → Augmentation → Preprocessing → MobileNetV2 (frozen).
   - GlobalAveragePooling2D → Dropout → Dense(1).
   - Compile with Adam optimizer, Binary Crossentropy loss, and accuracy metric.

5. **Initial Training**
   - Train for 5 epochs with frozen base.
   - Plot training vs validation accuracy and loss.
   - Observe strong generalization (>90% validation accuracy).

6. **Fine-Tuning**
   - Unfreeze deeper layers (from layer 126 onward).
   - Freeze earlier layers to preserve low-level features.
   - Re-compile with reduced learning rate (`0.001`).
   - Continue training for 5 more epochs.
   - Plot curves with fine-tuning marker.

---

## 🧠 Key Concepts

- **Transfer Learning**: Reusing pre-trained models on new tasks.
- **Feature Extraction**: Using frozen base layers to extract general features.
- **Fine-Tuning**: Unfreezing deeper layers to adapt to dataset-specific features.
- **Binary Crossentropy Loss**:

$$
  L = -\frac{1}{N}\sum_{i=1}^{N} \Big[ y_i \cdot \log(\sigma(z_i)) + (1-y_i) \cdot \log(1-\sigma(z_i)) \Big]
$$

where $(z_i)$ is the logit, $(\sigma(z_i))$ is the sigmoid function, and $(y_i \in \{0,1\})$.

---

## 📊 Results

- **Stage 1 (Frozen Base)**:
  - Validation accuracy quickly rises above 90%.
  - Loss decreases steadily, showing effective learning.

- **Stage 2 (Fine-Tuning)**:
  - Deeper layers adapt to alpaca dataset.
  - Accuracy improves further, with smoother convergence.
  - Reduced learning rate prevents catastrophic forgetting.

---

## ✅ Takeaways

- Always visualize dataset samples and augmented images before training.
- Use frozen pre-trained models for quick convergence on small datasets.
- Fine-tuning deeper layers improves performance but requires careful learning rate control.
- Plotting accuracy and loss curves helps monitor overfitting and generalization.

---

## 🚀 How to Run

1. Place dataset in `dataset/` directory with subfolders for each class (`alpaca`, `not alpaca`).
2. Run the notebook step by step:
   - Dataset preparation
   - Data augmentation
   - Base model inspection
   - Custom model definition
   - Training (initial + fine-tuning)
3. Observe plots for accuracy and loss trends.

---

## 📖 References

- TensorFlow Documentation: [https://www.tensorflow.org](https://www.tensorflow.org)
- MobileNetV2 Paper: _Sandler et al., MobileNetV2: Inverted Residuals and Linear Bottlenecks (2018)_

---
