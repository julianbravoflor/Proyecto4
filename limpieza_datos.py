# C:\PYTHON\Proyecto4\limpieza_datos.py

import pandas as pd
import pickle
import numpy as np
import os

def limpiar_y_tratar_nulos(df_path):
    """
    Carga el DataFrame, realiza la limpieza (duplicados) y el tratamiento 
    de nulos mediante imputación por la mediana en columnas numéricas.
    """
    
    # 1. Cargar el DataFrame
    if not os.path.exists(df_path):
        raise FileNotFoundError(f"Error: El archivo de estado {df_path} no existe. Ejecuta Opción 1.")
        
    with open(df_path, 'rb') as f:
        df = pickle.load(f)
        
    df_inicial_shape = df.shape
    num_nulos_inicial = df.isnull().sum().sum()
    
    explicacion = "El proceso de limpieza y tratamiento de nulos se realizó siguiendo los siguientes pasos:<br>"

    # -------------------------------------------------------------------------
    # 2. Eliminación de Duplicados
    # -------------------------------------------------------------------------
    duplicados_antes = df.duplicated().sum()
    df.drop_duplicates(inplace=True)
    duplicados_despues = df_inicial_shape[0] - df.shape[0]
    
    explicacion += f"<h3>1. Eliminación de Duplicados 🧼</h3>"
    explicacion += f"Se detectaron y eliminaron **{duplicados_despues}** filas duplicadas. El DataFrame ahora tiene **{df.shape[0]}** filas.<br>"
    
    # -------------------------------------------------------------------------
    # 3. Tratamiento de Valores Nulos (Imputación por la Mediana)
    # -------------------------------------------------------------------------
    
    # Columnas numéricas donde se espera imputar nulos
    columnas_imputar = ['Ingresos_Mensuales', 'Porcentaje_Endeudamiento']
    nulos_imputados = {}
    
    for col in columnas_imputar:
        # Forzar el tipo a float para evitar problemas si hay cadenas inesperadas
        df[col] = pd.to_numeric(df[col], errors='coerce') 
        
        nulos_antes = df[col].isnull().sum()
        if nulos_antes > 0:
            mediana = df[col].median()
            df[col].fillna(mediana, inplace=True)
            nulos_imputados[col] = {'cantidad': nulos_antes, 'mediana': round(mediana, 2)}
            
    # Chequeo de nulos en la variable target (si existieran, se eliminarían)
    nulos_target = df['nivel_riesgo'].isnull().sum()
    if nulos_target > 0:
        df.dropna(subset=['nivel_riesgo'], inplace=True)
        explicacion += f"Se eliminaron **{nulos_target}** filas con nulos en la variable objetivo (`nivel_riesgo`)."
    
    explicacion += "<h3>2. Tratamiento de Valores Nulos (NaN) 🧮</h3>"
    
    if nulos_imputados:
        explicacion += "Se utilizó la **mediana** para imputar los nulos en las variables numéricas continuas:"
        explicacion += "<ul>"
        for col, info in nulos_imputados.items():
            explicacion += f"<li>**{col}**: Se imputaron **{info['cantidad']}** nulos con el valor de la mediana (**{info['mediana']}**).</li>"
        explicacion += "</ul>"
    else:
        explicacion += "No se encontraron nulos en las columnas numéricas principales (`Ingresos_Mensuales`, `Porcentaje_Endeudamiento`)."

    num_nulos_final = df.isnull().sum().sum()
    explicacion += f"<br>Número total de nulos antes: **{num_nulos_inicial}**. Número total de nulos después: **{num_nulos_final}**."
    
    # 4. Serializar el DataFrame limpio
    with open(df_path, 'wb') as f:
        pickle.dump(df, f)
        
    explicacion += f"<br>El DataFrame limpio ha sido guardado en **{df_path}** para la siguiente etapa (Opción 3)."

    return df, explicacion