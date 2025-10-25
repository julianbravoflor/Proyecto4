# C:\PYTHON\Proyecto4\test_crediavanza.py

import unittest
import os
import pandas as pd
import pickle
from unittest.mock import patch, mock_open

# Importar los módulos del proyecto
# Asegúrate de que los archivos .py estén en la carpeta del proyecto
import limpieza_datos
import codificacion_categoricas
import prediccion_riesgo

# --- Configuración de Archivos de Prueba ---

DATAFRAME_TEST_FILE = 'test_dataframe_actual.pkl'
ENCODER_TEST_FILE = 'test_target_encoder.pkl'
SCALER_TEST_FILE = 'test_scaler_data.pkl'
MODELOS_TEST_FILE = 'test_modelos_entrenados.pkl'

# Datos de prueba simulando el CSV de entrada
RAW_DATA = {
    'Edad': [30, 40, 50, 60, 35, 25],
    'Ingresos_Mensuales': [4000.0, 5000.0, 3000.0, 7000.0, None, 1500.0], # Nulo
    'Ocupacion': ['Empleado', 'Autónomo', 'Jubilado', 'Jubilado', 'Empleado', 'Estudiante'],
    'Historial_Crediticio': ['Bueno', 'Malo', 'Regular', None, 'Malo', 'Bueno'], # Nulo
    'Nivel_Educativo': ['Superior', 'Media', 'Postgrado', 'Superior', 'Media', 'Superior'],
    'Estado_Civil': ['Casado', 'Soltero', 'Divorciado', 'Viudo', 'Casado', 'Soltero'],
    'Numero_Dependientes': [1, 3, 0, 0, 2, 0],
    'Porcentaje_Endeudamiento': [25.0, 45.0, 15.0, 55.0, 30.0, 60.0],
    'nivel_riesgo': ['bajo', 'alto', 'medio', 'alto', 'bajo', 'alto']
}

# --- Clase de Pruebas ---

class TestCrediAvanza(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        """Prepara datos iniciales para todas las pruebas."""
        cls.df_raw = pd.DataFrame(RAW_DATA)
        
        # Simulamos la persistencia inicial del DataFrame
        with open(DATAFRAME_TEST_FILE, 'wb') as f:
            pickle.dump(cls.df_raw, f)

    @classmethod
    def tearDownClass(cls):
        """Limpia los archivos de prueba generados."""
        for f in [DATAFRAME_TEST_FILE, ENCODER_TEST_FILE, SCALER_TEST_FILE, MODELOS_TEST_FILE]:
            if os.path.exists(f):
                os.remove(f)

    # --------------------------------------------------------
    # Prueba 1: Limpieza de Datos
    # --------------------------------------------------------
    def test_1_limpieza_datos(self):
        """Prueba la imputación de nulos en columnas numéricas y categóricas."""
        
        # Ejecutar la limpieza
        df_limpio, explicacion = limpieza_datos.limpiar_y_tratar_nulos(DATAFRAME_TEST_FILE)
        
        # 1. Verificar el tamaño
        self.assertEqual(df_limpio.shape, (6, 9), "El número de filas/columnas no debe cambiar.")

        # 2. Verificar que no haya nulos después de la limpieza
        self.assertEqual(df_limpio.isnull().sum().sum(), 0, "Debe haber 0 valores nulos después de la limpieza.")

        # 3. Verificar imputación numérica (Ingresos_Mensuales)
        # La mediana de Ingresos_Mensuales debe ser (4000+5000+3000+7000+1500)/5 = 4100.0
        # El valor nulo (fila 4) debe ser rellenado con la mediana 4100.0
        self.assertAlmostEqual(df_limpio.loc[4, 'Ingresos_Mensuales'], 4100.0, places=2, 
                               "La imputación de Ingresos_Mensuales no es correcta.")

        # 4. Verificar imputación categórica (Historial_Crediticio)
        # La moda de Historial_Crediticio debe ser 'Bueno' (2 ocurrencias) o 'Malo' (2 ocurrencias)
        # Dependerá del orden de Pandas, pero verificamos que no sea nulo.
        self.assertIsInstance(df_limpio.loc[3, 'Historial_Crediticio'], str, 
                              "La imputación categórica no es correcta.")
        
        # Guardamos el estado limpio para la siguiente prueba
        with open(DATAFRAME_TEST_FILE, 'wb') as f:
            pickle.dump(df_limpio, f)


    # --------------------------------------------------------
    # Prueba 2: Codificación de Variables
    # --------------------------------------------------------
    def test_2_codificacion_variables(self):
        """Prueba la codificación OHE (X) y Label Encoding (Y)."""
        
        # Ejecutar la codificación (carga el estado limpio de la prueba 1)
        df_codificado, explicacion = codificacion_categoricas.codificar_variables(
            DATAFRAME_TEST_FILE, ENCODER_TEST_FILE)
            
        # 1. Verificar Label Encoding (Y)
        # 'nivel_riesgo' debe ser numérico.
        self.assertTrue(pd.api.types.is_numeric_dtype(df_codificado['nivel_riesgo']), 
                        "La columna 'nivel_riesgo' debe ser numérica.")
        
        # 2. Verificar One-Hot Encoding (OHE)
        # Columnas originales categóricas: Ocupacion (4), Historial (3), Nivel (3), Estado (3)
        # Total categóricas: 13. Con drop_first=True se eliminan 4 columnas (una por cada variable)
        # Columnas iniciales (limpias): 9
        # Columnas OHE esperadas: 9 (Iniciales) - 4 (Categóricas originales) + 13 (Nuevas categorías) - 4 (drop_first) = 14
        self.assertEqual(df_codificado.shape[1], 14, 
                         "El número de columnas codificadas no es el esperado (14).")

        # 3. Verificar una columna OHE (Ocupacion_Autónomo debe existir)
        self.assertTrue('Ocupacion_Autónomo' in df_codificado.columns, 
                        "Falta la columna 'Ocupacion_Autónomo'.")
                        
        # 4. Verificar el LabelEncoder guardado
        self.assertTrue(os.path.exists(ENCODER_TEST_FILE), 
                        "El encoder de la variable objetivo no fue guardado.")

    # --------------------------------------------------------
    # Prueba 3: Simulación de Predicción
    # --------------------------------------------------------
    # Nota: No podemos probar el entrenamiento sin simular los modelos. 
    # Aquí simularemos la predicción asumiendo que el entrenamiento se completó.
    def test_3_prediccion_simple(self):
        """Simula una predicción usando el módulo de predicción."""

        # Los archivos de estado (codificación) de las pruebas anteriores son necesarios.
        self.assertTrue(os.path.exists(ENCODER_TEST_FILE), "Prerrequisito: Encoder no existe.")
        
        # Creamos objetos simulados para el modelo y el escalador (ya que no entrenamos aquí)
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import StandardScaler
        
        # Creamos un modelo simple que siempre predice 'bajo' (código 0)
        class MockModel:
            def predict(self, X):
                return np.array([0]) # 0 corresponde a 'bajo' en la simulación

        # Creamos un escalador falso que no hace nada
        class MockScaler:
            def transform(self, X):
                return X.values # Devolvemos los valores sin escalar (no afectará al MockModel)

        # 1. Cargar el DataFrame codificado para obtener los nombres de las columnas
        with open(DATAFRAME_TEST_FILE, 'rb') as f:
            df_codificado = pickle.load(f)
            
        # 2. Crear los archivos de estado del modelo y escalador simulados
        mock_model = MockModel()
        mock_scaler = MockScaler()
        
        modelos_data = {
            'Arbol_Decision': mock_model,
            # Guardamos los nombres de las columnas en X_test para que prediccion_riesgo las lea
            'X_test': df_codificado.drop(columns=['nivel_riesgo']), 
            'Y_test': df_codificado['nivel_riesgo']
        }
        with open(MODELOS_TEST_FILE, 'wb') as f:
            pickle.dump(modelos_data, f)
            
        with open(SCALER_TEST_FILE, 'wb') as f:
            pickle.dump(mock_scaler, f)
            
        # 3. Datos de prueba para la predicción
        datos_entrada = {
            'Edad': '45',
            'Ingresos_Mensuales': '5000',
            'Numero_Dependientes': '2',
            'Porcentaje_Endeudamiento': '25.0',
            'Ocupacion': 'Empleado',
            'Historial_Crediticio': 'Bueno',
            'Nivel_Educativo': 'Superior',
            'Estado_Civil': 'Casado'
        }
        
        # 4. Ejecutar la predicción
        prediccion = prediccion_riesgo.predecir_riesgo(datos_entrada)
        
        # 5. Verificar el resultado (debe ser 'bajo' según nuestro MockModel)
        # Asumimos que la primera clase del LabelEncoder es 'bajo' o 'Bajo'
        with open(ENCODER_TEST_FILE, 'rb') as f:
            le = pickle.load(f)
            
        expected_label = le.classes_[0] # El mock model predice 0
        
        self.assertEqual(prediccion, expected_label, 
                         f"La predicción debe coincidir con la etiqueta esperada: {expected_label}.")

# --- Ejecución de las Pruebas ---
if __name__ == '__main__':
    # Necesario para que NumPy esté disponible en la simulación
    import numpy as np 
    unittest.main(argv=['first-arg-is-ignored'], exit=False)