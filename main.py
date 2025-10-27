# C:\PYTHON\Proyecto4\main.py

from flask import Flask, render_template, redirect, url_for, request, flash 
import os
import pickle
import atexit
import traceback


# Importar los módulos de las diferentes opciones
import carga_csv
import limpieza_datos
import codificacion_categoricas  # Módulo Opción 3 (Implementado)
import entrenamiento_modelos     # Módulo Opción 4 (Implementado)
import evaluacion_modelos
import prediccion_riesgo

# --- Constantes y Configuración Inicial ---
app = Flask(__name__, template_folder='templates')
# Clave secreta necesaria para las notificaciones flash
app.config['SECRET_KEY'] = 'una_clave_secreta_para_crediavanza' 

# Nombres de archivos de estado
DATAFRAME_FILE = 'dataframe_actual.pkl'
SECUENCIA_FILE = 'secuencia_ejecucion.pkl'
MODELOS_FILE = 'modelos_entrenados.pkl' 
TARGET_ENCODER_FILE = 'target_encoder.pkl' # <-- Archivo generado en Opción 3
SCALER_FILE = 'scaler_data.pkl'           # <-- Archivo generado en Opción 4

# Control de estado de las opciones ejecutadas
# {'opcion_numero': True/False}
estado_ejecucion = {}

# Función para limpiar archivos de estado al finalizar el programa
def cleanup():
    """Elimina los archivos de estado al cerrar la aplicación."""
    # 🚨 LISTA DE ARCHIVOS COMPLETA (CRÍTICO PARA OPCIÓN 4) 🚨
    files_to_clean = [DATAFRAME_FILE, SECUENCIA_FILE, MODELOS_FILE, TARGET_ENCODER_FILE, SCALER_FILE]
    for file in files_to_clean:
        if os.path.exists(file):
            os.remove(file)
            print(f"Limpiado archivo de estado: {file}")

atexit.register(cleanup)

def cargar_estado():
    """Carga el estado de ejecución desde el archivo, si existe."""
    global estado_ejecucion
    if os.path.exists(SECUENCIA_FILE):
        try:
            with open(SECUENCIA_FILE, 'rb') as f:
                estado_ejecucion = pickle.load(f)
            print("Estado de ejecución cargado.")
        except Exception as e:
            print(f"Error al cargar estado, reiniciando: {e}")
            estado_ejecucion = {} 
    else:
        print("No se encontró archivo de estado, inicializando.")
        estado_ejecucion = {} 

def guardar_estado():
    """Guarda el estado de ejecución en el archivo."""
    with open(SECUENCIA_FILE, 'wb') as f:
        pickle.dump(estado_ejecucion, f)
    print("Estado de ejecución guardado.")

# Cargar el estado al iniciar la aplicación
cargar_estado()

# --- RUTAS PRINCIPALES ---

@app.route('/')
def menu_principal():
    """
    Muestra el menú principal, calculando la última opción ejecutada.
    """
    global estado_ejecucion
    ejecutadas = [op for op, estado in estado_ejecucion.items() if estado]
    ultima_opcion = max(ejecutadas) if ejecutadas else 0 
    
    return render_template('menu_principal.html', ultima_opcion=ultima_opcion)


@app.route('/ejecutar_opcion/<int:num_opcion>', methods=['POST'])
def ejecutar_opcion(num_opcion):
    """Ruta centralizada para manejar las llamadas POST del menú."""
    
    opciones_rutas = {
        1: 'opcion1_carga_csv',
        2: 'opcion2_limpieza_datos',
        3: 'opcion3_codificacion',
        4: 'opcion4_entrenamiento',
        5: 'opcion5_evaluacion',
        6: 'opcion6_formulario'
    }

    if num_opcion == 7:
        flash('El programa ha finalizado. Cierra el navegador y presiona CTRL+C en la consola.', 'danger')
        return redirect(url_for('menu_principal')) 

    if num_opcion in opciones_rutas:
        return redirect(url_for(opciones_rutas[num_opcion]))
    
    flash('Opción no válida seleccionada.', 'warning')
    return redirect(url_for('menu_principal'))

# --- RUTAS DE EJECUCIÓN (GET) ---

@app.route('/opcion1_carga_csv')
def opcion1_carga_csv():
    """Ejecuta la Opción 1: Carga y visualización del CSV."""
    
    global estado_ejecucion 
    
    try:
        df_original, explicacion = carga_csv.cargar_y_mostrar_csv(DATAFRAME_FILE)
        
        tabla_html = df_original.to_html(classes=['table', 'table-striped'], index=False)
        
        estado_ejecucion = {1: True} 
        guardar_estado()
        
        return render_template('carga_csv.html', 
                               explicacion=explicacion, 
                               tabla_df=tabla_html, 
                               opcion_num=1)
        
    except FileNotFoundError as e:
        error_msg = str(e)
        return render_template('error.html', 
                               error_title="Error de Archivo", 
                               error_message=error_msg,
                               show_back_button=True)
    except Exception as e:
        error_msg = f"Ocurrió un error inesperado al procesar el CSV: {e}"
        return render_template('error.html', 
                               error_title="Error de Ejecución", 
                               error_message=error_msg,
                               show_back_button=True)

# C:\PYTHON\Proyecto4\main.py (Modificación en opcion2_limpieza_datos)

@app.route('/opcion2_limpieza_datos')
def opcion2_limpieza_datos():
    """Ejecuta la Opción 2: Limpieza de datos."""
    
    global estado_ejecucion 
    
    if not estado_ejecucion.get(1, False):
        flash('ERROR: Debes ejecutar la Opción 1 antes de la Opción 2.', 'danger')
        return redirect(url_for('menu_principal'))

    try:
        # 🚨 MODIFICACIÓN: Recibe tres valores 🚨
        df_limpio, explicacion, boxplots_html = limpieza_datos.limpiar_y_tratar_nulos(DATAFRAME_FILE)
        
        tabla_html = df_limpio.head(10).to_html(classes=['table', 'table-striped'], index=False)
        
        estado_ejecucion[2] = True
        guardar_estado()
        
        # 🚨 MODIFICACIÓN: Envía 'boxplots_html' a la plantilla 🚨
        return render_template('limpieza_datos.html', 
                               explicacion=explicacion,
                               tabla_df=tabla_html,
                               boxplots=boxplots_html,
                               opcion_num=2)
        
    except Exception as e:
        error_msg = f"Ocurrió un error durante la limpieza de datos: {e}"
        return render_template('error.html', 
                               error_title="Error de Ejecución", 
                               error_message=error_msg,
                               show_back_button=True)

@app.route('/opcion3_codificacion')
def opcion3_codificacion():
    """Ejecuta la Opción 3: Codificación de variables categóricas."""
    
    global estado_ejecucion 
    
    if not estado_ejecucion.get(2, False):
        flash('ERROR: Debes ejecutar la Opción 2 antes de la Opción 3.', 'danger')
        return redirect(url_for('menu_principal'))

    try:
        df_codificado, explicacion = codificacion_categoricas.codificar_variables(
            DATAFRAME_FILE, TARGET_ENCODER_FILE)
        
        tabla_html = df_codificado.head(5).to_html(classes=['table', 'table-striped', 'table-bordered'], index=False)
        
        estado_ejecucion[3] = True
        guardar_estado()
        
        return render_template('codificacion_categoricas.html', 
                               explicacion=explicacion,
                               tabla_df=tabla_html,
                               opcion_num=3)
        
    except Exception as e:
        error_msg = f"Ocurrió un error durante la codificación de datos: {e}"
        return render_template('error.html', 
                               error_title="Error de Ejecución", 
                               error_message=error_msg,
                               show_back_button=True)


# ----------------------------------------------------------------------
# Opción 4 - Entrenamiento de Modelos
# ----------------------------------------------------------------------
@app.route('/opcion4_entrenamiento')
def opcion4_entrenamiento():
    """Ejecuta la Opción 4: Entrenamiento de modelos."""
    
    global estado_ejecucion
    
    # 1. Control de secuencia
    if not estado_ejecucion.get(3, False):
        flash('ERROR: Debes ejecutar la Opción 3 antes de la Opción 4.', 'danger')
        return redirect(url_for('menu_principal'))

    # 2. Ejecutar la lógica del módulo
    try:
        resultado_entrenamiento, explicacion = entrenamiento_modelos.entrenar_modelos(DATAFRAME_FILE, MODELOS_FILE)
        
        # 3. Actualizar el estado
        estado_ejecucion[4] = True
        guardar_estado()
        
        # 4. Renderizar el resultado
        return render_template('entrenamiento_modelos.html', 
                               explicacion=explicacion,
                               resultado=resultado_entrenamiento,
                               opcion_num=4)
        
    except Exception as e:
        # 🚨 ¡ESTA LÍNEA REVELARÁ EL ERROR REAL! 🚨
        print("--- INICIO TRACEBACK DE ERROR EN OPCIÓN 4 ---")
        traceback.print_exc()
        print("--- FIN TRACEBACK ---")

        error_msg = f"Ocurrió un error. El sistema no pudo ejecutar el entrenamiento. Motivo: {e}. Por favor, revisa el terminal para ver el Traceback completo."
        
        # Si el error es FileNotFoundError, especificamos
        if "FileNotFoundError" in str(e):
             error_msg += f" (Se sospecha que falta el archivo: {DATAFRAME_FILE})"
             
        return render_template('error.html', 
                               error_title="Error de Ejecución (Opción 4)", 
                               error_message=error_msg,
                               show_back_button=True)
# ----------------------------------------------------------------------
# Opción 5
# ----------------------------------------------------------------------

# C:\PYTHON\Proyecto4\main.py (Opción 5)

@app.route('/opcion5_evaluacion')
def opcion5_evaluacion():
    """Ejecuta la Opción 5: Evaluación de modelos."""

    global estado_ejecucion

    # 1. Control de secuencia
    if not estado_ejecucion.get(4, False): 
        flash('ERROR: Debes ejecutar la Opción 4 antes de la Opción 5.', 'danger')
        return redirect(url_for('menu_principal'))

    # 2. Ejecutar la lógica de evaluación
    try:
        resultado_evaluacion, explicacion = evaluacion_modelos.evaluar_modelos(
            MODELOS_FILE, TARGET_ENCODER_FILE)

        # 3. Actualizar el estado
        estado_ejecucion[5] = True
        guardar_estado()

        # 4. Renderizar el resultado
        return render_template('evaluacion_modelos.html', 
                               explicacion=explicacion,
                               resultado=resultado_evaluacion,
                               opcion_num=5)

    except Exception as e:
        error_msg = f"Ocurrió un error durante la evaluación de modelos: {e}"
        return render_template('error.html', 
                               error_title="Error de Ejecución", 
                               error_message=error_msg,
                               show_back_button=True)

# ----------------------------------------------------------------------
# Opción 6
# ----------------------------------------------------------------------
@app.route('/opcion6_formulario', methods=['GET'])
def opcion6_formulario():
    """Muestra el formulario para ingresar datos nuevos."""

    global estado_ejecucion
    if not estado_ejecucion.get(4, False):
        flash('ERROR: Debes ejecutar la Opción 4 antes de usar el formulario.', 'danger')
        return redirect(url_for('menu_principal'))

    # Lógica para elegir el modelo que se usa (por defecto Árbol de Decisión)
    modelo_activo = "Árbol de Decisión"

    # Datos estáticos para cargar el formulario HTML
    opciones_select = {
        'Ocupacion': ['Empleado', 'Autónomo', 'Estudiante', 'Jubilado', 'Desempleado'],
        'Historial_Crediticio': ['Bueno', 'Regular', 'Malo', 'Sin Historial'],
        'Nivel_Educativo': ['Básica', 'Media', 'Superior', 'Postgrado'],
        'Estado_Civil': ['Soltero', 'Casado', 'Divorciado', 'Viudo']
    }

    return render_template('formulario_prediccion.html', 
                           opcion_num=6, 
                           modelo_activo=modelo_activo,
                           opciones=opciones_select)

@app.route('/predecir', methods=['POST'])
def predecir():
    """Procesa los datos del formulario y realiza la predicción."""

    if not estado_ejecucion.get(4, False):
        flash('ERROR: Estado no válido. Ejecuta la Opción 4 antes de predecir.', 'danger')
        return redirect(url_for('menu_principal'))

    # Recoger todos los datos del formulario
    datos_formulario = request.form.to_dict()

    try:
        # Llamar a la lógica de predicción
        riesgo_predicho = prediccion_riesgo.predecir_riesgo(datos_formulario)

        # Renderizar la página de resultados
        return render_template('resultado_prediccion.html', 
                               datos=datos_formulario, 
                               riesgo=riesgo_predicho,
                               opcion_num=6)

    except Exception as e:
        error_msg = f"Error al procesar la predicción: {e}"
        return render_template('error.html', 
                               error_title="Error de Predicción", 
                               error_message=error_msg,
                               show_back_button=True)

# --- Ejecución de la Aplicación ---
if __name__ == '__main__':
    print(f"Iniciando CrediAvanza. Asegúrate que 'proyecto.csv' está disponible.")
    app.run(debug=True, use_reloader=False)