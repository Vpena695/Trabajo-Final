
import streamlit as st
import pandas as pd
import joblib
import os

# --- Configuración inicial y carga de modelos ---

st.set_page_config(page_title="Sistema de Aprobación o Rechazo de Créditos", layout="centered")

# Asegurarse de que el directorio de trabajo es el correcto para cargar los modelos
# Esto es crucial si la app.py se ejecuta en un entorno diferente a Colab
# donde los modelos fueron guardados.
# Para una aplicación en Colab, asumimos que los archivos .pkl están en el mismo directorio
# o en una ruta accesible como '/content/drive/MyDrive/...' si se monta Drive.

# Descomentar y ajustar la siguiente línea si los modelos no están en el mismo directorio
# os.chdir('/content/drive/MyDrive/Trabajo Final. Análisis de Datos con Inteligencia Artificial')

# Cargar el modelo de clasificación
# Asegúrate de que el archivo 'mejor_modelo.pkl' esté en la ruta correcta
try:
    model = joblib.load('mejor_modelo.pkl')
except FileNotFoundError:
    st.error("Error: 'mejor_modelo.pkl' no encontrado. Asegúrate de que el archivo existe y la ruta es correcta.")
    st.stop()

# Cargar el pipeline de preprocesamiento
try:
    pipeline_preproc = joblib.load('pipeline_preproc.pkl')
    scaler = pipeline_preproc['minmax_scaler'] # Asumiendo que MinMaxScaler está bajo esta clave
except FileNotFoundError:
    st.error("Error: 'pipeline_preproc.pkl' no encontrado. Asegúrate de que el archivo existe y la ruta es correcta.")
    st.stop()
except KeyError:
    st.error("Error: 'minmax_scaler' no encontrado en 'pipeline_preproc.pkl'. Verifica la estructura del pipeline.")
    st.stop()


# --- Interfaz de usuario con Streamlit ---

st.title('📊 Sistema de Aprobación o Rechazo de Créditos')
st.markdown("---")

st.write("Por favor, introduce los datos del solicitante para evaluar su crédito:")

# Controles interactivos para los datos del solicitante
# Los rangos se establecen en base a un entendimiento general de los datos o de los rangos usados en el notebook

loan_amount = st.slider(
    'Valor del Crédito (en pesos)',
    min_value=1_000_000,    # Asumiendo un mínimo razonable
    max_value=35_000_000,   # Asumiendo un máximo razonable, ajustado por los datos originales (max ~30.7M)
    value=15_000_000,       # Valor predeterminado
    step=500_000,
    format='%.0f'
)

loan_term = st.slider(
    'Plazo del Crédito (en años)',
    min_value=1,
    max_value=20,
    value=10,
    step=1
)

cibil_score = st.slider(
    'Puntaje Crediticio (CIBIL Score)',
    min_value=300,
    max_value=900,
    value=700,
    step=10
)

residential_assets_value = st.slider(
    'Valor en Activos Residenciales (en pesos)',
    min_value=0,
    max_value=30_000_000,  # Ajustado por los datos originales (max ~29.1M)
    value=5_000_000,
    step=250_000,
    format='%.0f'
)

no_of_dependents = st.selectbox(
    'Número de Dependientes',
    options=[0, 1, 2, 3, 4, 5],
    index=2 # Valor predeterminado, e.g., 2 dependientes
)

st.markdown("---")

# Botón para realizar la predicción
if st.button('Analizar Crédito'):
    # Crear un DataFrame con los datos de entrada en el orden correcto
    # Las columnas deben coincidir con las características de entrenamiento del modelo
    input_data = pd.DataFrame([{
        'loan_amount': loan_amount,
        'loan_term': loan_term,
        'cibil_score': cibil_score,
        'residential_assets_value': residential_assets_value,
        'no_of_dependents': no_of_dependents
    }])

    # Ordenar las columnas para asegurar que coincidan con el entrenamiento del modelo
    # Este orden fue definido en 'features_order' durante el preprocesamiento
    features_order = ['loan_amount', 'loan_term', 'cibil_score', 'residential_assets_value', 'no_of_dependents']
    input_data = input_data[features_order]

    # Aplicar la transformación de escalado
    # Usamos .transform() porque el scaler ya fue fit_transform en el entrenamiento
    scaled_input_data = scaler.transform(input_data)

    # Convertir el array transformado de vuelta a DataFrame para predict
    scaled_input_df = pd.DataFrame(scaled_input_data, columns=features_order)

    # Realizar la predicción
    prediction = model.predict(scaled_input_df)
    prediction_proba = model.predict_proba(scaled_input_df)

    st.subheader('Resultado del Análisis:')

    # Interpretar y mostrar los resultados
    if prediction[0] == 0: # 0: Aprobado (definido en el notebook anterior)
        st.success('✅ Crédito Aprobado')
        st.write(f"Probabilidad de Aprobación: {prediction_proba[0][0]*100:.2f}%")
        st.write(f"Probabilidad de Rechazo: {prediction_proba[0][1]*100:.2f}%")
    else: # 1: Rechazado (definido en el notebook anterior)
        st.error('❌ Crédito Rechazado')
        st.write(f"Probabilidad de Rechazo: {prediction_proba[0][1]*100:.2f}%")
        st.write(f"Probabilidad de Aprobación: {prediction_proba[0][0]*100:.2f}%")

    st.markdown("---")
    st.info("Nota: Esta es una predicción basada en el modelo entrenado y los datos históricos. No garantiza el resultado final de una solicitud de crédito real.")
