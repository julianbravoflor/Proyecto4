# C:\PYTHON\Proyecto4\evaluacion_modelos.py

import pickle
import os
from sklearn.metrics import classification_report

# Nombres de archivos de estado
MODELOS_FILE = 'modelos_entrenados.pkl'
TARGET_ENCODER_FILE = 'target_encoder.pkl'

def evaluar_modelos(modelos_path, encoder_path):
    """
    Carga los modelos entrenados y los datos de prueba, calcula las métricas
    de rendimiento (Precision, Recall, F1-Score) y genera el reporte.

    Args:
        modelos_path (str): Ruta al diccionario de modelos entrenados.
        encoder_path (str): Ruta al LabelEncoder de la variable objetivo.

    Returns:
        tuple: (dict con resultados detallados de la evaluación, str con la explicación)
    """
    
    # 1. Cargar modelos, datos de prueba y LabelEncoder
    if not os.path.exists(modelos_path):
        raise FileNotFoundError(f"Error: El archivo de modelos entrenados {modelos_path} no existe. Ejecuta Opción 4.")
    if not os.path.exists(encoder_path):
        raise FileNotFoundError(f"Error: El archivo de codificador {encoder_path} no existe. Ejecuta Opción 3.")
        
    with open(modelos_path, 'rb') as f:
        modelos_data = pickle.load(f)
        
    with open(encoder_path, 'rb') as f:
        le = pickle.load(f)

    # Datos de prueba guardados en la Opción 4 (X_test_scaled y Y_test)
    X_test = modelos_data['X_test']
    Y_test = modelos_data['Y_test']
    knn_model = modelos_data['KNN']
    dt_model = modelos_data['Arbol_Decision']
    
    # 2. Obtener los nombres de las clases originales (para el reporte)
    target_names = le.classes_.tolist()

    # 3. Realizar predicciones
    knn_pred = knn_model.predict(X_test)
    dt_pred = dt_model.predict(X_test)

    # 4. Generar Reportes de Clasificación
    knn_report_str = classification_report(Y_test, knn_pred, target_names=target_names, output_dict=False, zero_division=0)
    dt_report_str = classification_report(Y_test, dt_pred, target_names=target_names, output_dict=False, zero_division=0)
    
    # Obtener el accuracy de forma directa
    knn_accuracy = knn_model.score(X_test, Y_test)
    dt_accuracy = dt_model.score(X_test, Y_test)

    # 5. Generar Explicación
    explicacion = "<h3>Proceso de Evaluación</h3>"
    explicacion += f"Se utilizaron los modelos **KNN** y **Árbol de Decisión** entrenados en la Opción 4, junto con el **conjunto de prueba (20% de los datos)**."
    explicacion += "Para evaluar el rendimiento, se calcularon métricas clave por clase (Bajo, Medio, Alto) y de forma general."
    explicacion += "Las métricas utilizadas son:"
    explicacion += "<ul>"
    explicacion += "<li>**Precision**: De todas las predicciones positivas, ¿cuántas fueron correctas?</li>"
    explicacion += "<li>**Recall**: De todos los casos positivos reales, ¿cuántos predijo correctamente? (Importante para evitar falsos negativos).</li>"
    explicacion += "<li>**F1-Score**: Media armónica entre Precision y Recall.</li>"
    explicacion += "</ul>"
    
    # 6. Devolver resultados
    resultado_evaluacion = {
        'KNN_Report': knn_report_str,
        'DT_Report': dt_report_str,
        'KNN_Accuracy': f"{knn_accuracy:.4f}",
        'DT_Accuracy': f"{dt_accuracy:.4f}",
        'Mensaje': "La evaluación de ambos modelos ha finalizado.",
    }

    return resultado_evaluacion, explicacion