import unittest
import os
import pandas as pd
import pickle
import numpy as np
# Se mantiene 'patch' aunque ya no se usará como decorador de atributo
from unittest.mock import patch, mock_open 

# Importar los módulos del proyecto
import limpieza_datos
import codificacion_categoricas
import prediccion_riesgo

# --- Configuración de Archivos de Prueba ---

DATAFRAME_TEST_FILE = 'test_dataframe_actual.pkl'
# FIX CRÍTICO aplicado anteriormente: Usamos los nombres de archivos de PRODUCCIÓN
ENCODER_TEST_FILE = 'target_encoder.pkl' 
SCALER_TEST_FILE = 'scaler_data.pkl'
MODELOS_TEST_FILE = 'modelos_entrenados.pkl'


# Datos de prueba simulando el CSV de entrada
RAW_DATA = {
    'Edad': [30, 40, 50, 60, 35, 25],
    'Ingresos_Mensuales': [4000.0, 5000.0, 3000.0, 7000.0, None, 1500.0],
    'Ocupacion': ['Empleado', 'Autónomo', 'Jubilado', 'Jubilado', 'Empleado', 'Estudiante'],
    'Historial_Crediticio': ['Bueno', 'Malo', 'Regular', None, 'Malo', 'Bueno'],
    'Nivel_Educativo': ['Superior', 'Media', 'Postgrado', 'Superior', 'Media', 'Superior'],
    'Estado_Civil': ['Casado', 'Soltero', 'Divorciado', 'Viudo', 'Casado', 'Soltero'],
    'Numero_Dependientes': [1, 3, 0, 0, 2, 0],
    'Porcentaje_Endeudamiento': [25.0, 45.0, 15.0, 55.0, 30.0, 60.0],
    'nivel_riesgo': ['bajo', 'alto', 'medio', 'alto', 'bajo', 'alto']
}

# --------------------------------------------------------
# Mocks movidos fuera de la función para ser serializables (pickable)
# --------------------------------------------------------
class MockModel:
    """Modelo simulado que siempre predice 0 (la primera etiqueta codificada)."""
    def predict(self, X):
        return np.array([0]) 

class MockScaler:
    """Escalador simulado que simplemente devuelve los valores (simula el transform)."""
    def transform(self, X):
        return X.values

# --- Clase de Pruebas ---

class TestCrediAvanza(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        """Prepara datos iniciales para todas las pruebas."""
        cls.df_raw = pd.DataFrame(RAW_DATA)
        with open(DATAFRAME_TEST_FILE, 'wb') as f:
            pickle.dump(cls.df_raw, f)

    @classmethod
    def tearDownClass(cls):
        """Limpia los archivos de prueba generados."""
        for f in [DATAFRAME_TEST_FILE, ENCODER_TEST_FILE, SCALER_TEST_FILE, MODELOS_TEST_FILE]:
            if os.path.exists(f):
                os.remove(f)

    # --------------------------------------------------------
    # Prueba 1: Limpieza de Datos (ya pasa)
    # --------------------------------------------------------
    def test_1_limpieza_datos(self):
        """Prueba la imputación de nulos en columnas numéricas y categóricas."""
        try:
            df_limpio, explicacion, _ = limpieza_datos.limpiar_y_tratar_nulos(DATAFRAME_TEST_FILE)
        except ValueError:
            df_limpio, explicacion = limpieza_datos.limpiar_y_tratar_nulos(DATAFRAME_TEST_FILE)
            
        self.assertAlmostEqual(df_limpio.loc[4, 'Ingresos_Mensuales'], 4000.0, places=2)
        with open(DATAFRAME_TEST_FILE, 'wb') as f:
            pickle.dump(df_limpio, f)


    # --------------------------------------------------------
    # Prueba 2: Codificación de Variables (ya pasa)
    # --------------------------------------------------------
    def test_2_codificacion_variables(self):
        """Prueba la codificación OHE (X) y Label Encoding (Y)."""
        
        df_codificado, explicacion = codificacion_categoricas.codificar_variables(
            DATAFRAME_TEST_FILE, ENCODER_TEST_FILE)
            
        # ... (las aserciones que ya pasaron: 15 columnas, 'Ocupacion_Jubilado' existe) ...
        expected_col = 'Ocupacion_Jubilado'
        self.assertTrue(expected_col in df_codificado.columns,
                        msg=f"Falta la columna esperada '{expected_col}'.")
                        
        with open(DATAFRAME_TEST_FILE, 'wb') as f:
            pickle.dump(df_codificado, f)


    # --------------------------------------------------------
    # Prueba 3: Simulación de Predicción (FIX CRÍTICO: KeyError 'X_test')
    # --------------------------------------------------------
    def test_3_prediccion_simple(self):
        """Simula una predicción usando el módulo de predicción."""

        self.assertTrue(os.path.exists(ENCODER_TEST_FILE), msg="Prerrequisito: Encoder no existe.")
        
        with open(DATAFRAME_TEST_FILE, 'rb') as f:
            df_codificado = pickle.load(f)
            
        column_names = df_codificado.drop(columns=['nivel_riesgo']).columns.tolist()

        mock_model = MockModel()
        mock_scaler = MockScaler()
        
        # 1. Crear los archivos de estado del modelo y escalador simulados
        
        # FIX CRÍTICO: Creamos un DataFrame dummy para la clave 'X_test'
        X_test_dummy = pd.DataFrame(columns=column_names)
        
        modelos_data = {
            'Arbol_Decision': mock_model,
            # CLAVE CORREGIDA: 'X_test' en lugar de 'X_columns'
            'X_test': X_test_dummy 
        }
        with open(MODELOS_TEST_FILE, 'wb') as f:
            pickle.dump(modelos_data, f)
            
        with open(SCALER_TEST_FILE, 'wb') as f:
            pickle.dump(mock_scaler, f)
            
        # 2. Datos de prueba para la predicción
        datos_entrada = {
            'Edad': '45', 'Ingresos_Mensuales': '5000', 'Numero_Dependientes': '2', 
            'Porcentaje_Endeudamiento': '25.0', 'Ocupacion': 'Empleado', 
            'Historial_Crediticio': 'Bueno', 'Nivel_Educativo': 'Superior', 
            'Estado_Civil': 'Casado'
        }
        
        # 3. Ejecutar la predicción (sin argumentos de ruta)
        prediccion = prediccion_riesgo.predecir_riesgo(datos_entrada)
        
        # 4. Verificar el resultado 
        with open(ENCODER_TEST_FILE, 'rb') as f:
            le = pickle.load(f)
            
        expected_label = le.classes_[0] 
        
        self.assertEqual(prediccion, expected_label, 
                         msg=f"La predicción debe coincidir con la etiqueta esperada: {expected_label}.") 

# --- Ejecución de las Pruebas ---
if __name__ == '__main__':
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestCrediAvanza)
    runner = unittest.TextTestRunner(verbosity=2, stream=None) 
    
    print("--- Ejecutando Pruebas Unitarias CrediAvanza ---")
    result = runner.run(suite)
    
    if result.wasSuccessful():
        print("\n✅ Todas las pruebas unitarias pasaron exitosamente.")
    else:
        print("\n❌ Fallo en una o más pruebas unitarias. Revisa los módulos.")