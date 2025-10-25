# C:\PYTHON\Proyecto4\prediccion_riesgo.py (VERSIÓN FINAL Y ROBUSTA)

import pandas as pd
import pickle
import os
import numpy as np

# Nombres de archivos de estado
MODELOS_FILE = 'modelos_entrenados.pkl'
TARGET_ENCODER_FILE = 'target_encoder.pkl'
SCALER_FILE = 'scaler_data.pkl'

# Esta lista ahora es solo una referencia general. Usaremos las columnas de X_test.
COLUMNAS_REFERENCIA = [
    'Edad', 'Ingresos_Mensuales', 'Numero_Dependientes', 'Porcentaje_Endeudamiento',
    'Ocupacion', 'Historial_Crediticio', 'Nivel_Educativo', 'Estado_Civil'
]

# Definimos las columnas que el modelo final SÍ espera
COLUMNAS_MODELO = [] # Se llenará dinámicamente

def _limpiar_valor_categorico(valor):
    """
    Función auxiliar para limpiar y normalizar los valores categóricos.
    """
    # Intentamos ser menos sensibles a los espacios pero mantenemos la capitalización
    return valor.strip()

def predecir_riesgo(datos_formulario):
    """
    Carga los transformadores y el modelo, procesa los datos de entrada y devuelve la predicción.
    """
    global COLUMNAS_MODELO

    # 1. Cargar transformadores y modelos
    try:
        with open(MODELOS_FILE, 'rb') as f:
            modelos_data = pickle.load(f)
        
        with open(TARGET_ENCODER_FILE, 'rb') as f:
            le = pickle.load(f)
            
        with open(SCALER_FILE, 'rb') as f:
            scaler = pickle.load(f)

    except FileNotFoundError as e:
        raise FileNotFoundError(f"Error al cargar archivos de ML. Ejecuta las opciones 3 y 4. Detalle: {e}")

    # CRÍTICO: Obtener el orden de columnas exacto del conjunto de prueba escalado guardado
    # El X_test guardado en modelos_data (Opción 4) es un DataFrame escalado
    COLUMNAS_MODELO = modelos_data['X_test'].columns.tolist() 
    
    # Seleccionamos el modelo a usar (Árbol de Decisión)
    modelo_elegido = modelos_data['Arbol_Decision']

    # 2. Convertir los datos de entrada en el formato esperado (DataFrame)
    
    # Crea un DataFrame de una fila inicial con valores cero, usando el ORDEN y NOMBRES exactos
    df_entrada = pd.DataFrame(0, index=[0], columns=COLUMNAS_MODELO)

    # 3. Asignar valores numéricos directos
    try:
        df_entrada['Edad'] = int(datos_formulario.get('Edad', 0))
        df_entrada['Ingresos_Mensuales'] = float(datos_formulario.get('Ingresos_Mensuales', 0.0))
        df_entrada['Numero_Dependientes'] = int(datos_formulario.get('Numero_Dependientes', 0))
        
        pct_endeudamiento_str = datos_formulario.get('Porcentaje_Endeudamiento', '35.0').strip()
        if pct_endeudamiento_str:
            df_entrada['Porcentaje_Endeudamiento'] = float(pct_endeudamiento_str)
        else:
            df_entrada['Porcentaje_Endeudamiento'] = 35.0 
            
    except ValueError as e:
        raise ValueError(f"Error en datos numéricos del formulario: {e}")
    
    # 4. Aplicar One-Hot Encoding a las variables categóricas
    
    mapeo_columnas = {
        'Ocupacion': 'Ocupacion', 
        'Historial_Crediticio': 'Historial_Crediticio', 
        'Nivel_Educativo': 'Nivel_Educativo', 
        'Estado_Civil': 'Estado_Civil'
    }
    
    for key_form, prefix in mapeo_columnas.items():
        valor_formulario = datos_formulario.get(key_form, '')
        
        # CRÍTICO: Limpiar el valor para construir el nombre de la columna
        # Se asume que el valor de la opción del formulario es la etiqueta que usó Pandas.
        valor_limpio = _limpiar_valor_categorico(valor_formulario)
        
        # Construir el nombre de la columna codificada
        col_ohe = f'{prefix}_{valor_limpio}'
        
        # 🚨 Búsqueda flexible: Ignoramos si la columna no existe (drop_first=True)
        # Solo marcamos si el nombre existe en el listado de columnas del modelo.
        if col_ohe in df_entrada.columns:
            df_entrada[col_ohe] = 1
            
    # 5. Aplicar escalado
    # El scaler transforma el DataFrame.
    datos_escalados_np = scaler.transform(df_entrada)
    
    # 6. Predicción
    # ¡CRÍTICO! Necesitamos pasar la matriz de características escaladas
    prediccion_codificada = modelo_elegido.predict(datos_escalados_np)
    
    # 7. Decodificación
    prediccion_decodificada = le.inverse_transform(prediccion_codificada)
    
    return prediccion_decodificada[0]