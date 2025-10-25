# C:\PYTHON\Proyecto4\codificacion_categoricas.py

import pandas as pd
import pickle
import os
from sklearn.preprocessing import LabelEncoder

# Nombre de archivo para guardar el encoder de la variable objetivo (Target)
TARGET_ENCODER_FILE = 'target_encoder.pkl'

def codificar_variables(df_path, target_encoder_path):
    """
    Carga el DataFrame limpio, realiza One-Hot Encoding en variables categóricas 
    (excepto la Target) y Label Encoding en la variable Target.

    Args:
        df_path (str): Ruta al DataFrame de estado (dataframe_actual.pkl).
        target_encoder_path (str): Ruta donde guardar el encoder de la Target.

    Returns:
        tuple: (pd.DataFrame codificado, str con la explicación del proceso)
    """
    
    # 1. Cargar el DataFrame limpio
    if not os.path.exists(df_path):
        raise FileNotFoundError(f"Error: El archivo de estado {df_path} no existe. Ejecuta Opción 1 y 2.")
        
    with open(df_path, 'rb') as f:
        df = pickle.load(f)
        
    df_inicial_cols = df.shape[1]
    
    explicacion = "El proceso de codificación de variables se realizó en dos partes:<br>"

    # -------------------------------------------------------------------------
    # 2. Codificación de la Variable Objetivo (Target: nivel_riesgo)
    # -------------------------------------------------------------------------
    
    target_column = 'nivel_riesgo'
    le = LabelEncoder()
    
    # Label Encoding (mapeo a 0, 1, 2...)
    df[target_column] = le.fit_transform(df[target_column])
    
    # Guardar el LabelEncoder para la predicción inversa
    with open(target_encoder_path, 'wb') as f:
        pickle.dump(le, f)
    
    explicacion += f"<h3>1. Codificación de la Variable Objetivo: `{target_column}` 🔢</h3>"
    explicacion += "Se usó **Label Encoding** para transformar las categorías en números enteros. Este `LabelEncoder` se guardó para decodificar las predicciones futuras."
    explicacion += "<ul>"
    explicacion += f"<li>Clases originales: {', '.join(le.classes_)}</li>"
    explicacion += f"<li>Mapeo (ejemplo): {le.classes_[0]} -> 0, {le.classes_[1]} -> 1, etc.</li>"
    explicacion += "</ul>"

    # -------------------------------------------------------------------------
    # 3. Codificación de Variables Predictoras (One-Hot Encoding)
    # -------------------------------------------------------------------------
    
    # Variables categóricas a codificar (excluyendo la Target y numéricas)
    cols_a_codificar = ['Ocupacion', 'Historial_Crediticio', 'Nivel_Educativo', 'Estado_Civil']
    
    # One-Hot Encoding (Crea una nueva columna por cada categoría)
    df_codificado = pd.get_dummies(df, columns=cols_a_codificar, drop_first=True, dtype=int)
    
    cols_finales = df_codificado.shape[1]
    
    explicacion += f"<h3>2. Codificación de Variables Predictoras (X) 🔥</h3>"
    explicacion += f"Se aplicó **One-Hot Encoding** (usando `drop_first=True` para evitar multicolinealidad) a: {', '.join(cols_a_codificar)}."
    explicacion += f"El número de columnas aumentó de {df_inicial_cols} a **{cols_finales}**."
    explicacion += "<br>Las nuevas columnas generadas se basan en el nombre original y el valor de la categoría (ej: `Ocupacion_Autónomo`)."
    
    # 4. Serializar el DataFrame codificado
    with open(df_path, 'wb') as f:
        pickle.dump(df_codificado, f)
        
    explicacion += f"<br>El DataFrame codificado ha sido guardado en **{df_path}** y el encoder en **{target_encoder_path}** para la siguiente etapa (Opción 4)."

    return df_codificado, explicacion