# C:\PYTHON\Proyecto4\generar_datos.py (VERSIÓN CON LÓGICA DE RIESGO Y AJUSTE DE INGRESOS)

import pandas as pd
import numpy as np

# Semilla para que los resultados sean reproducibles
np.random.seed(42)

NUM_REGISTROS = 10000

# --- Definición de Rangos y Descripciones ---

data = {}

# 1. Edad (Rango: 18 a 110)
data['Edad'] = np.random.randint(18, 111, size=NUM_REGISTROS)

# 2. Ingresos_Mensuales (AJUSTADO: 0.00 a 10000.00 €/mes)
# Usamos una Gamma Distribution para sesgar los ingresos hacia el rango bajo/medio
MAX_INGRESOS = 10000.00
# Generación de la distribución gamma (ajustada para que la mayoría caiga por debajo de 6000)
ingresos_raw = np.random.gamma(shape=5, scale=800, size=NUM_REGISTROS) + 500

# Aplicar el límite superior
ingresos_raw[ingresos_raw > MAX_INGRESOS] = MAX_INGRESOS

# Aplicar el límite inferior (0.00)
ingresos_raw[ingresos_raw < 0] = 0.00

data['Ingresos_Mensuales'] = np.round(ingresos_raw, 2)

# 3. Ocupacion (Categórica)
opciones_ocupacion = ['Empleado', 'Autónomo', 'Estudiante', 'Jubilado', 'Desempleado']
data['Ocupacion'] = np.random.choice(opciones_ocupacion, size=NUM_REGISTROS, p=[0.45, 0.25, 0.15, 0.10, 0.05])

# 4. Historial_Crediticio (Categórica, con nulos)
opciones_historial = ['Bueno', 'Regular', 'Malo', 'Sin Historial', np.nan]
data['Historial_Crediticio'] = np.random.choice(opciones_historial, size=NUM_REGISTROS, p=[0.35, 0.25, 0.20, 0.15, 0.05])

# 5. Nivel_Educativo (Categórica)
opciones_educacion = ['Básica', 'Media', 'Superior', 'Postgrado']
data['Nivel_Educativo'] = np.random.choice(opciones_educacion, size=NUM_REGISTROS, p=[0.10, 0.30, 0.40, 0.20])

# 6. Estado_Civil (Categórica)
opciones_estado_civil = ['Casado', 'Soltero', 'Divorciado', 'Viudo']
data['Estado_Civil'] = np.random.choice(opciones_estado_civil, size=NUM_REGISTROS, p=[0.40, 0.35, 0.15, 0.10])

# 7. Numero_Dependientes (Entero)
data['Numero_Dependientes'] = np.random.poisson(lam=1.5, size=NUM_REGISTROS)
data['Numero_Dependientes'][data['Numero_Dependientes'] > 5] = 5 # Limitar a un máximo razonable

# 8. Porcentaje_Endeudamiento (Continuo, con nulos)
data['Porcentaje_Endeudamiento'] = np.random.normal(loc=30, scale=15, size=NUM_REGISTROS)
data['Porcentaje_Endeudamiento'][data['Porcentaje_Endeudamiento'] < 0] = 5.0 # Mínimo 5%
data['Porcentaje_Endeudamiento'][data['Porcentaje_Endeudamiento'] > 75] = 75.0 # Máximo 75%
data['Porcentaje_Endeudamiento'] = np.round(data['Porcentaje_Endeudamiento'], 2)

# Añadir algunos nulos
nulos_mask = np.random.choice([False, True], size=NUM_REGISTROS, p=[0.95, 0.05])
data['Porcentaje_Endeudamiento'][nulos_mask] = np.nan

# --- Creación del DataFrame para aplicar la lógica ---
df_nuevo = pd.DataFrame(data)

# --- 9. Lógica de Asignación de Nivel de Riesgo (Target) ---

# Inicializar todos con riesgo 'medio' por defecto
df_nuevo['nivel_riesgo'] = 'medio'

# Definición de umbrales y factores
ALTO_ENDEUDAMIENTO_UMBRAL = 45.0
BAJO_INGRESO_UMBRAL = 2500.0
JOVEN_UMBRAL = 25
SENIOR_UMBRAL = 60
DEPENDENCIA_ALTA_UMBRAL = 3

# 1. Asignar RIESGO ALTO
condiciones_alto = (
    # Factor Crediticio/Financiero
    (df_nuevo['Historial_Crediticio'].isin(['Malo', 'Sin Historial'])) |
    (df_nuevo['Porcentaje_Endeudamiento'] > ALTO_ENDEUDAMIENTO_UMBRAL) |
    
    # Factor Socioeconómico
    (df_nuevo['Ingresos_Mensuales'] < BAJO_INGRESO_UMBRAL) |
    (df_nuevo['Ocupacion'].isin(['Desempleado', 'Estudiante']) & (df_nuevo['Ingresos_Mensuales'] < 1500)) |
    (df_nuevo['Numero_Dependientes'] >= DEPENDENCIA_ALTA_UMBRAL)
)
df_nuevo.loc[condiciones_alto, 'nivel_riesgo'] = 'alto'

# 2. Asignar RIESGO BAJO (Sobreescribe 'medio' y 'alto' en algunos casos si las condiciones son muy fuertes)
condiciones_bajo = (
    # Factor Crediticio/Financiero
    (df_nuevo['Historial_Crediticio'] == 'Bueno') &
    (df_nuevo['Porcentaje_Endeudamiento'] < 20.0) &
    
    # Factor Socioeconómico
    (df_nuevo['Ingresos_Mensuales'] >= 5000.0) &
    (df_nuevo['Ocupacion'].isin(['Empleado', 'Jubilado', 'Autónomo'])) &
    (df_nuevo['Nivel_Educativo'].isin(['Superior', 'Postgrado']))
)
df_nuevo.loc[condiciones_bajo, 'nivel_riesgo'] = 'bajo'

# 3. Ajuste de transiciones (para evitar categorías demasiado puras)
# Si es alto, pero tiene buen historial, tiene chance de bajar a medio
condiciones_alto_suavizado = (
    (df_nuevo['nivel_riesgo'] == 'alto') & 
    (df_nuevo['Historial_Crediticio'] == 'Bueno') &
    (df_nuevo['Edad'] > JOVEN_UMBRAL) 
)
df_nuevo.loc[condiciones_alto_suavizado, 'nivel_riesgo'] = np.random.choice(['medio', 'alto'], size=condiciones_alto_suavizado.sum(), p=[0.4, 0.6])

# 4. Ajuste de riesgo para el grupo de mayor edad (Menos riesgo si son estables)
condiciones_jubilado_estable = (
    (df_nuevo['Edad'] >= SENIOR_UMBRAL) & 
    (df_nuevo['Ocupacion'] == 'Jubilado') & 
    (df_nuevo['nivel_riesgo'] == 'medio')
)
df_nuevo.loc[condiciones_jubilado_estable, 'nivel_riesgo'] = np.random.choice(['bajo', 'medio'], size=condiciones_jubilado_estable.sum(), p=[0.7, 0.3])


# --- Creación y Guardado del DataFrame ---

# Reordenar las columnas al formato esperado
columnas_ordenadas = [
    'Edad', 'Ingresos_Mensuales', 'Ocupacion', 'Historial_Crediticio', 
    'Nivel_Educativo', 'Estado_Civil', 'Numero_Dependientes', 
    'Porcentaje_Endeudamiento', 'nivel_riesgo'
]
df_nuevo = df_nuevo[columnas_ordenadas]

# Guardar en un nuevo archivo CSV
NOMBRE_NUEVO_CSV = 'proyecto_1000.csv'
df_nuevo.to_csv(NOMBRE_NUEVO_CSV, index=False)

print(f"\n--- Generación de Datos Finalizada ---")
print(f"Se ha creado el archivo: {NOMBRE_NUEVO_CSV}")
print(f"Registros generados: {df_nuevo.shape[0]}")
print(f"Rango de Ingresos verificado: {df_nuevo['Ingresos_Mensuales'].min():.2f} a {df_nuevo['Ingresos_Mensuales'].max():.2f} €/mes")
print(f"Distribución de Riesgo:\n{df_nuevo['nivel_riesgo'].value_counts()}")