# C:\PYTHON\PYTHON\Proyecto4\carga_csv.py

import pandas as pd
import pickle
import os

# RUTA CRÍTICA: El sistema asume que 'proyecto.csv' está en la carpeta raíz del proyecto.
#CSV_PATH = 'C:\\PYTHON\\Proyecto4\\proyecto.csv' 
CSV_PATH = 'C:\\PYTHON\\Proyecto4\\proyecto_1000.csv'

def cargar_y_mostrar_csv(dataframe_file):
    """
    Carga el archivo CSV de origen, realiza una inspección básica y serializa 
    el DataFrame al archivo de estado.

    Args:
        dataframe_file (str): Nombre del archivo de estado donde se guardará el DataFrame.

    Returns:
        tuple: (pd.DataFrame cargado, str con la explicación del proceso)
    """
    
    # 1. Verificar si el CSV de origen existe
    if not os.path.exists(CSV_PATH):
        # Esta excepción se captura en main.py y muestra el mensaje al usuario
        raise FileNotFoundError(f"El archivo CSV de origen 'proyecto.csv' no se encuentra en la ruta: {CSV_PATH}. Asegúrate de que existe.")
        
    # 2. Cargar el DataFrame
    df = pd.read_csv(CSV_PATH)
    
    # 3. Serializar el DataFrame al archivo de estado
    # ESTE ES EL PASO CRÍTICO QUE CREA 'dataframe_actual.pkl'
    with open(dataframe_file, 'wb') as f:
        pickle.dump(df, f)
        
    explicacion = "<h3>Carga Exitosa</h3>"
    explicacion += f"Se cargó el archivo **proyecto.csv** desde la ruta: `{CSV_PATH}`."
    explicacion += f"El DataFrame cargado tiene **{df.shape[0]} filas** y **{df.shape[1]} columnas**."
    explicacion += f"<br>El estado del DataFrame inicial ha sido guardado en el archivo **`{dataframe_file}`** para los siguientes pasos (Opción 2)."
    
    # 4. Devolver el DataFrame y la explicación
    return df, explicacion