# C:\PYTHON\Proyecto4\entrenamiento_modelos.py (VERSIÓN CORREGIDA)

import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# Nombres de archivos de estado (los mismos que en main.py)
DATAFRAME_FILE = 'dataframe_actual.pkl'
MODELOS_FILE = 'modelos_entrenados.pkl'
SCALER_FILE = 'scaler_data.pkl' 
TARGET_ENCODER_FILE = 'target_encoder.pkl' # Necesario para decodificar los nombres

def entrenar_modelos(df_path, modelos_path):
    """
    Carga el DataFrame codificado, divide los datos, escala las variables 
    y entrena los modelos de clasificación (KNN y Árbol de Decisión).
    """
    
    # 1. Cargar el DataFrame codificado
    if not os.path.exists(df_path):
        raise FileNotFoundError(f"Error: El archivo de estado {df_path} no existe. Ejecuta Opción 1, 2 y 3.")
        
    with open(df_path, 'rb') as f:
        df = pickle.load(f)

    # 2. Separar características (X) y variable objetivo (Y)
    X = df.drop(columns=['nivel_riesgo'])
    Y = df['nivel_riesgo']
    
    # 3. División en conjuntos de entrenamiento y prueba (80/20)
    # CRÍTICO: Usamos 'stratify=Y' para mantener la proporción de la variable objetivo
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42, stratify=Y)
    
    # 4. Escalado de Características (Normalización de variables)
    scaler = StandardScaler()
    
    # Ajustamos y transformamos el conjunto de entrenamiento
    X_train_scaled_np = scaler.fit_transform(X_train)
    # Solo transformamos el conjunto de prueba
    X_test_scaled_np = scaler.transform(X_test)

    # 🚨 CRÍTICO: Reconvertir a DataFrame para mantener los nombres de las características 🚨
    # Esto soluciona el error 'The feature names should match'
    X_train_scaled = pd.DataFrame(X_train_scaled_np, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled_np, columns=X_test.columns)
    
    # Guardar el StandardScaler para usarlo en la predicción futura (Opción 6)
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)
    
    # 5. Inicialización y Entrenamiento de Modelos
    
    # Modelo 1: K-Nearest Neighbors (KNN) - USA DATOS ESCALADOS
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_scaled, Y_train)
    
    # Modelo 2: Árbol de Decisión - USA DATOS ESCALADOS (MEJOR PRÁCTICA EN ESTE FLUJO)
    # Aunque DT no requiere escalado, usar los datos escalados aquí 
    # y en el score de prueba nos simplifica la gestión de datos de prueba
    dt_model = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)
    dt_model.fit(X_train_scaled, Y_train) 
    
    # 6. Almacenamiento de modelos y metadatos
    modelos_entrenados = {
        'KNN': knn_model,
        'Arbol_Decision': dt_model,
        # Guardamos la versión ESCALADA para la Opción 5
        'X_test': X_test_scaled, 
        'Y_test': Y_test
    }
    
    with open(modelos_path, 'wb') as f:
        pickle.dump(modelos_entrenados, f)

    # 7. Generar Explicación y Resultados
    
    explicacion = "<h3>1. División y Escalado de Datos 📊</h3>"
    explicacion += f"Se dividió el DataFrame en conjuntos de entrenamiento (80%) y prueba (20%)."
    explicacion += f"El conjunto de entrenamiento tiene **{len(X_train)}** filas y el de prueba **{len(X_test)}** filas."
    explicacion += f"Se aplicó **Normalización (StandardScaler)** para centrar las variables, y el **DataFrame resultante conservó los nombres de las columnas**, crucial para la predicción."

    explicacion += "<h3>2. Entrenamiento de Clasificadores 🧠</h3>"
    
    # Cálculo de accuracy simple para mostrar resultados preliminares
    # CRÍTICO: Usar X_test_scaled para evaluar ambos modelos
    knn_accuracy = knn_model.score(X_test_scaled, Y_test)
    dt_accuracy = dt_model.score(X_test_scaled, Y_test)
    
    resultado_entrenamiento = {
        'Mensaje': "Entrenamiento finalizado. Los modelos se han guardado con éxito.",
        'KNN_Accuracy': f"{knn_accuracy:.4f}",
        'DT_Accuracy': f"{dt_accuracy:.4f}",
        'Modelos_Guardados': modelos_path,
        'Scaler_Guardado': SCALER_FILE
    }

    explicacion += f"<ul>"
    explicacion += f"<li>**KNN (k=5)**: Entrenado con datos escalados. Accuracy preliminar en prueba: **{resultado_entrenamiento['KNN_Accuracy']}**</li>"
    explicacion += f"<li>**Árbol de Decisión (max_depth=5)**: Entrenado con datos escalados. Accuracy preliminar en prueba: **{resultado_entrenamiento['DT_Accuracy']}**</li>"
    explicacion += "</ul>"
    explicacion += f"Todos los modelos y los datos de prueba (`X_test_scaled`, `Y_test`) se han guardado en el archivo **`{modelos_path}`** para su posterior **evaluación (Opción 5)**."

    return resultado_entrenamiento, explicacion