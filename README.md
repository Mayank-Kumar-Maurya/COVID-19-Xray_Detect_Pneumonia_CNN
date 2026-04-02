# COVID-19 X-ray Pneumonia Detection using CNN

A PyTorch-based CNN model for binary classification of chest X-ray images into **Normal** and **Pneumonia**.  
This project is designed to support rapid COVID-19 related screening using chest radiography.

## Background

The 2019 novel coronavirus (COVID-19) created a major diagnostic challenge because infected patients may show pneumonia-like patterns on chest X-rays and CT scans that are not always easy for the human eye to identify. Timely detection is important because it helps reduce false negatives, avoids unnecessary false positives, and supports faster medical decision-making.

Radiological studies have reported that COVID-19 patients often show:
- Bilateral involvement.
- Ground-glass opacity.
- Subsegmental and lobular consolidation.

Because of these patterns, chest X-ray based classification can be useful as a screening support tool.

## Project Goal

The goal of this project is to classify chest X-ray images into:

- **Normal**
- **Pneumonia**

A Convolutional Neural Network (CNN) is used to learn the visual patterns from the images and predict the correct class.

## Model Summary

- **Framework:** PyTorch
- **Model Type:** Convolutional Neural Network
- **Loss Function:** `CrossEntropyLoss`
- **Optimizer:** `Adam`
- **Epochs:** 10
- **Accuracy:** 95.0%

## Training Code

```python
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters())

epochs = 10

for epoch in range(epochs):
  running_train_loss = 0.0

  for images, labels in train_loader:
    optimizer.zero_grad()

    outputs = model.forward(images)
    loss = criterion(outputs, labels) # loss computation
    loss.backward() # backward propogation
    optimizer.step() # parameter updation

    running_train_loss += loss.item()

  epoch_train_loss = running_train_loss/len(train_loader)

  print(f"epoch = {epoch+1}/{epochs}, & loss = {epoch_train_loss}")

accuracy = 95.0%
```

## Dataset Structure

```bash
data/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```


```

## How It Works

1. Chest X-ray images are loaded and preprocessed.
2. Images are passed into the CNN model.
3. The model learns features using convolutional layers.
4. The final layer predicts one of two classes:
   - Normal
   - Pneumonia

## Installation

```bash
git clone https://github.com/Mayank-Kumar-Maurya/COVID-19-Xray_Detect_Pneumonia_CNN.git
cd COVID-19-Xray_Detect_Pneumonia_CNN
```

## Training

```bash
python src/train.py
```

## Prediction

```bash
python src/predict.py --image path/to/xray.jpg
```

## Results

- **Accuracy:** 95.0%
- **Output Classes:** Normal, Pneumonia

## Limitations

- This is a screening support model, not a replacement for medical diagnosis.
- Results depend on the quality and diversity of the dataset.
- Clinical validation is required before real-world use.

## Future Improvements

- Add transfer learning with pre-trained models.
- Improve performance with a larger dataset.
- Expand classification to multiple classes such as COVID-19, viral pneumonia, and normal.
