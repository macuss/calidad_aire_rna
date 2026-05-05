import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense



# CARGA CSV

df = pd.read_csv("calidad-aire.csv")

print("Columnas:")
print(df.columns)

print("\nPrimeras filas:")
print(df.head())



df = df[[
    'CO_CENTENARIO',
    'NO2_CENTENARIO',
    'PM10_CENTENARIO'
]].copy()



# reemplaza s/d por NaN
df.replace("s/d", np.nan, inplace=True)

# reemplaza <0.05 por 0.05
df.replace("<0.05", 0.05, inplace=True)

# convierte a numérico
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# elimina nulos
df.dropna(inplace=True)

print("\nDatos limpios:")
print(df.head())



# VARIABLE OBJETIVO
# PM10 <= 50 => Saludable
# PM10 > 50 => No saludable

df["target"] = np.where(df["PM10_CENTENARIO"] <= 50, 0, 1)

print("\nCantidad por clase:")
print(df["target"].value_counts())



X = df[[
    'CO_CENTENARIO',
    'NO2_CENTENARIO',
    'PM10_CENTENARIO'
]]

y = df["target"]


scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)



# TRAIN / TEST

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42
)



# RNA

model = Sequential()

model.add(Dense(10, activation='relu', input_shape=(3,)))
model.add(Dense(6, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)



# ENTRENAMIENTO

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)



# EVALUACION-

loss, acc = model.evaluate(X_test, y_test, verbose=0)

print(f"\nAccuracy: {acc:.4f}")






# PREDICCIONES

y_pred = model.predict(X_test)
y_pred = (y_pred > 0.5).astype(int)

print("\nMatriz Confusión:")
print(confusion_matrix(y_test, y_pred))

print("\nReporte:")
print(classification_report(y_test, y_pred))



# GRAFICOS

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title("Accuracy")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title("Loss")
plt.legend()

plt.tight_layout()
plt.show()



# NUEVO CASO

nuevo = np.array([[0.8, 20, 35]])

nuevo = scaler.transform(nuevo)

pred = model.predict(nuevo)

if pred[0][0] > 0.5:
    print("\nResultado: NO SALUDABLE")
else:
    print("\nResultado: SALUDABLE")