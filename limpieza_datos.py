# C:\PYTHON\Proyecto4\limpieza_datos.py (VERSIÓN CON SEABORN)

import matplotlib
matplotlib.use('Agg')

import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns   # 🚨 NUEVO IMPORT
import io
import base64

DATAFRAME_FILE = 'dataframe_actual.pkl'

def _crear_boxplot_base64(df, columna):
    """
    Genera un boxplot para una columna usando Seaborn y lo codifica en base64 para HTML.
    """
    # Opcional: Establecer el estilo de Seaborn para mejor estética
    sns.set_style("whitegrid")
    
    fig, ax = plt.subplots(figsize=(7, 4))
    
    # 🚨 USO DE SEABORN: Genera el boxplot 
    # Usamos df[columna].dropna() ya que estamos generando el boxplot ANTES de la imputación de nulos
    sns.boxplot(x=df[columna].dropna(), ax=ax, color='skyblue')
    
    # Etiquetas y Título
    ax.set_title(f'Boxplot de {columna}', fontsize=14)
    ax.set_xlabel(columna, fontsize=12)

    # Detección simple de outliers (basado en la lógica del boxplot)
    # Calculado sobre los datos no nulos
    data_no_null = df[columna].dropna()
    q1 = data_no_null.quantile(0.25)
    q3 = data_no_null.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outliers = data_no_null[(data_no_null < lower_bound) | (data_no_null > upper_bound)]

    # Añadir texto sobre outliers
    info_text = f"Outliers detectados: {len(outliers)}\n"
    info_text += f"IQR: {iqr:.2f}\n"
    info_text += f"Límite superior: {upper_bound:.2f}"
    
    ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.8, edgecolor='gray'))
    
    # Guardar en buffer y codificar
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png')
    plt.close(fig)
    
    # Opcional: Restaurar el estilo por defecto si fuera necesario
    sns.set_style("darkgrid") 
    
    data = base64.b64encode(buf.getbuffer()).decode("ascii")
    return f"data:image/png;base64,{data}"


def limpiar_y_tratar_nulos(df_path):
    """
    Carga el DataFrame, trata nulos y genera los boxplots.
    """
    if not os.path.exists(df_path):
        raise FileNotFoundError(f"Error: El archivo de estado {df_path} no existe. Ejecuta Opción 1.")
        
    with open(df_path, 'rb') as f:
        df = pickle.load(f)

    # 1. Identificación de tipos de datos
    columnas_numericas = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    columnas_categoricas = df.select_dtypes(include=['object']).columns.tolist()
    
    # Lista para guardar los boxplots codificados
    boxplots_html = {} 

    # 2. Generación de Boxplots para variables numéricas (ANTES de la imputación)
    for col in columnas_numericas:
        # Excluimos columnas con pocos valores únicos que no se benefician de un boxplot
        if col not in ['Edad', 'Numero_Dependientes']: 
            try:
                # Generamos y guardamos la imagen codificada
                boxplot_b64 = _crear_boxplot_base64(df.copy(), col)
                boxplots_html[col] = boxplot_b64
            except Exception as e:
                # Esto puede ocurrir si la columna tiene demasiados nulos para IQR
                boxplots_html[col] = f"Error al generar boxplot: {e}"


    # 3. Imputación de Nulos (Lógica existente)
    
    # 3a. Imputación Numérica (por mediana)
    for col in ['Ingresos_Mensuales', 'Porcentaje_Endeudamiento']:
        if col in df.columns and df[col].isnull().any():
            mediana = df[col].median()
            df[col] = df[col].fillna(mediana) 

    # 3b. Imputación Categórica (por moda)
    for col in columnas_categoricas:
        if col in df.columns and df[col].isnull().any():
            moda = df[col].mode()[0]
            df[col] = df[col].fillna(moda) 

    # 4. Mensaje de explicación
    explicacion = "<h3>Tratamiento de Nulos y Análisis de Outliers</h3>"
    explicacion += "<h4>Nulos Tratados</h4>"
    explicacion += "<ul>"
    explicacion += "<li>Las variables numéricas con nulos (Ingresos_Mensuales, Porcentaje_Endeudamiento) fueron imputadas con la **mediana**.</li>"
    explicacion += "<li>Las variables categóricas con nulos (ej: Historial_Crediticio) fueron imputadas con la **moda**.</li>"
    explicacion += "</ul>"
    explicacion += "<h4>Análisis de Dispersión (Outliers)</h4>"
    explicacion += "A continuación, se muestran los *boxplots* de las variables financieras clave, calculados *antes* de la imputación de nulos, para visualizar su dispersión y detectar posibles *outliers* usando el rango intercuartil (IQR)."

    # 5. Guardar el estado limpio para la siguiente opción
    with open(df_path, 'wb') as f:
        pickle.dump(df, f)

    # 6. Devolver el DataFrame limpio, explicación y los boxplots
    return df, explicacion, boxplots_html