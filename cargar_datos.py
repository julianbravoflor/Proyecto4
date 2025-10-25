# C:\PYTHON\Proyecto4\cargar_datos.py

import pandas as pd
import os

def cargar_csv(nombre_archivo):
    """
    Carga el archivo CSV en un DataFrame de pandas.
    
    Args:
        nombre_archivo (str): Nombre del archivo CSV a cargar.
        
    Returns:
        pd.DataFrame: El DataFrame cargado.
    """
    # Asume que el CSV está en la misma carpeta que el módulo principal
    ruta_completa = os.path.join(os.getcwd(), nombre_archivo)
    
    print(f"Cargando archivo desde: {ruta_completa}")
    
    # Leer el CSV
    df = pd.read_csv(ruta_completa)
    
    print(f"Archivo '{nombre_archivo}' cargado exitosamente.")
    print(f"Dimensiones del DataFrame: {df.shape}")
    
    return df

# Solo para prueba local si se ejecuta este módulo solo
if __name__ == '__main__':  # <-- CORRECCIÓN A '__main__'
    try:
        # Nota: Aquí deberías especificar la ruta si no es el directorio actual
        df_prueba = cargar_csv('proyecto.csv') 
        print(df_prueba.head())
    except FileNotFoundError:
        print("Asegúrate de tener 'proyecto.csv' en el directorio correcto para la prueba.")