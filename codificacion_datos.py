# C:\PYTHON\Proyecto4\codificacion_datos.py

import pandas as pd
import pickle
import os

# Nombre de archivo para el dataframe serializado (debe ser el mismo que en main.py)
DATAFRAME_FILE = 'dataframe_actual.pkl'

def codificar_variables_categoricas():
    """
    Carga el DataFrame de estado, identifica y codifica las variables categóricas.
    
    Returns:
        tuple: (pd.DataFrame del DF codificado, str con la explicación del proceso)
    """
    if not os.path.exists(DATAFRAME_FILE):
        raise FileNotFoundError("Error: El DataFrame de la Opción 2 no se ha encontrado. Ejecuta la Opción 1 y 2 primero.")
        
    # Cargar el DataFrame desde el estado (Opción 2 - Limpio)
    with open(DATAFRAME_FILE, 'rb') as f:
        df = pickle.load(f)

    explicacion = "Se realizó la codificación de variables categóricas para preparar los datos para el entrenamiento del modelo. Se separaron las variables nominales de las ordinales:<br><br>"

    # 1. Definición de Variables Categóricas y su Tipo de Codificación
    
    # Variables Ordinales (Tienen un orden lógico)
    ordinal_mapping = {
        'Historial_Crediticio': {'Sin Historial': 0, 'Malo': 1, 'Regular': 2, 'Bueno': 3},
        'Nivel_Educativo': {'Básica': 0, 'Media': 1, 'Superior': 2, 'Postgrado': 3}
    }
    
    # Variables Nominales (No tienen un orden lógico, se usa One-Hot Encoding)
    nominal_cols = ['Ocupacion', 'Estado_Civil']
    
    explicacion += "<b>Variables Ordinales:</b> Historial_Crediticio y Nivel_Educativo. Se les aplicó mapeo manual:<br>"
    for col, mapping in ordinal_mapping.items():
        # Aplicar el mapeo ordinal
        df[col + '_Codificado'] = df[col].map(mapping)
        explicacion += f" - {col}: {mapping}<br>"
    
    explicacion += "<br><b>Variables Nominales:</b> Ocupacion y Estado_Civil. Se les aplicó One-Hot Encoding (Variables Dummy) usando `pd.get_dummies()`:<br>"
    
    # 2. Aplicar One-Hot Encoding a las nominales
    # get_dummies crea nuevas columnas (Ej: 'Ocupacion_Empleado', 'Ocupacion_Autónomo')
    df_encoded = pd.get_dummies(df, columns=nominal_cols, drop_first=True, prefix=nominal_cols)
    
    # 3. Eliminar las columnas categóricas originales (excepto la variable objetivo)
    # Se eliminan las columnas originales, dejando las nuevas codificadas
    cols_to_drop = list(ordinal_mapping.keys()) + nominal_cols
    df_final = df_encoded.drop(columns=cols_to_drop, errors='ignore')
    
    explicacion += " - Columnas eliminadas: " + ", ".join(cols_to_drop) + ".<br>"
    explicacion += f" - El DataFrame final tiene ahora **{df_final.shape[1]} columnas**, listo para el entrenamiento del modelo."

    # 4. Guardar el DataFrame codificado
    with open(DATAFRAME_FILE, 'wb') as f:
        pickle.dump(df_final, f)
        
    print("Codificación de datos completada y DataFrame actualizado en el estado.")
    
    return df_final, explicacion

# Para facilitar la visualización del DataFrame resultante en HTML
def generar_html_df_con_nuevas(df_codificado):
    """Convierte el DataFrame codificado a una tabla HTML mostrando solo las primeras 10 filas."""
    # Para evitar tablas demasiado grandes, mostramos solo las primeras y las últimas 5 filas
    df_muestra = pd.concat([df_codificado.head(5), df_codificado.tail(5)])
    return df_muestra.to_html(classes=['table', 'table-striped', 'table-bordered'], index=False)